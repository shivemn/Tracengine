"""Local username accounts and allowlisted, opt-in history."""

import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, SecretStr

router = APIRouter(prefix="/api")
LIFETIME = 14 * 86400
FINAL = {"cancelled", "expired", "completed", "none"}
DB = Path(__file__).resolve().parents[3] / "data" / "tracengine.db"
SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
 id TEXT PRIMARY KEY, handle TEXT UNIQUE NOT NULL, password TEXT NOT NULL,
 recovery TEXT NOT NULL, subscription TEXT UNIQUE, state TEXT NOT NULL DEFAULT 'none',
 paid_until INTEGER NOT NULL DEFAULT 0, cancelling INTEGER NOT NULL DEFAULT 0,
 checkout_until INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS sessions(
 token TEXT PRIMARY KEY, owner TEXT REFERENCES users(id) ON DELETE CASCADE, expires INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS scans(
 id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT REFERENCES users(id) ON DELETE CASCADE,
 created INTEGER NOT NULL, data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS scan_owner ON scans(owner,id);
"""
guard = threading.Lock()
slots = threading.BoundedSemaphore(2)
counters = OrderedDict()
ready = set()


@contextmanager
def database():
    path = Path(os.getenv("TRACENGINE_DB") or DB)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=4)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        with guard:
            if path not in ready or not path.stat().st_size:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript(SCHEMA)
                ready.add(path)
        with db:
            yield db
    finally:
        db.close()


def now():
    return int(time.time())


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def cookie():
    return "__Host-tracengine" if os.getenv("TRACENGINE_SECURE") == "1" else "tracengine"


def session(request, required=True):
    token = request.cookies.get(cookie())
    user = None
    if token:
        with database() as db:
            user = db.execute(
                "SELECT u.* FROM users u JOIN sessions s ON u.id=s.owner WHERE token=? AND expires>?",
                (digest(token), now()),
            ).fetchone()
    if required and not user:
        raise HTTPException(401, "Sign in to continue.")
    return user


def pro(user):
    return user["state"] in ("active", "completed") and user["paid_until"] > now()


def capacity(user):
    return 500 if pro(user) else 10


def public(user):
    if not user:
        return None
    return dict(
        handle=user["handle"],
        pro=pro(user),
        limit=capacity(user),
        state=user["state"],
        paidUntil=user["paid_until"],
        cancelling=bool(user["cancelling"]),
    )


# Single-process, bounded limiter. Trust the edge header only on a tunnel-only deployment.
def limit(request, kind, maximum, seconds):
    address = request.client.host if request.client else "local"
    if os.getenv("TRACENGINE_TUNNEL") == "1":
        address = request.headers.get("cf-connecting-ip", address)
    key = (kind, address)
    with guard:
        end, n = counters.pop(key, (0, 0))
        if end <= now():
            end, n = now() + seconds, 0
        counters[key] = (end, n + 1)
        if len(counters) > 8192:
            counters.popitem(last=False)
    if n >= maximum:
        raise HTTPException(
            429,
            "Too many requests. Please try again later.",
            headers={"Retry-After": str(max(1, end - now()))},
        )


@contextmanager
def password_slot(request):
    limit(request, "account", 20, 600)
    if not slots.acquire(False):
        raise HTTPException(429, "Sign-in is busy. Try again shortly.")
    try:
        yield
    finally:
        slots.release()


def password_hash(value, salt=None):
    salt = salt or secrets.token_hex(16)
    key = hashlib.scrypt(
        value.encode(), salt=bytes.fromhex(salt), n=32768, r=8, p=3, maxmem=64 * 1024 * 1024
    )
    return salt + "." + key.hex()


def matches(value, stored):
    return secrets.compare_digest(password_hash(value, stored.split(".")[0]), stored)


class Confirm(BaseModel):
    password: SecretStr


class Credentials(Confirm):
    handle: str
    recovery: SecretStr | None = None


@router.get("/account")
def account(request: Request):
    return {"user": public(session(request, False))}


@router.post("/auth/{action}")
def auth(action: str, data: Credentials, request: Request, response: Response):
    handle = data.handle.strip().lower()
    password = data.password.get_secret_value()
    if action not in ("register", "login", "recover"):
        raise HTTPException(404)
    if not re.fullmatch(r"[a-z0-9_]{3,32}", handle) or not 12 <= len(password) <= 128:
        raise HTTPException(
            422,
            "Use a 3–32 character username with letters, numbers or underscores and a 12–128 character password.",
        )
    recovery = None
    with password_slot(request), database() as db:
        if action == "login":
            user = db.execute("SELECT * FROM users WHERE handle=?", (handle,)).fetchone()
            stored = user["password"] if user else "00" * 16 + "." + "00" * 64
            if not matches(password, stored) or not user:
                raise HTTPException(401, "Check your username and password.")
            db.execute("BEGIN IMMEDIATE")
            if not db.execute(
                "SELECT 1 FROM users WHERE id=? AND password=?", (user["id"], stored)
            ).fetchone():
                raise HTTPException(401, "Please sign in again.")
        else:
            hashed = password_hash(password)
            recovery = secrets.token_urlsafe(24)
            if action == "register":
                try:
                    db.execute(
                        "INSERT INTO users(id,handle,password,recovery) VALUES(?,?,?,?)",
                        (secrets.token_hex(16), handle, hashed, digest(recovery)),
                    )
                except sqlite3.IntegrityError as exc:
                    raise HTTPException(409, "Choose another username.") from exc
            else:
                key = data.recovery.get_secret_value().strip() if data.recovery else ""
                if not db.execute(
                    "UPDATE users SET password=?,recovery=? WHERE handle=? AND recovery=?",
                    (hashed, digest(recovery), handle, digest(key)),
                ).rowcount:
                    raise HTTPException(401, "Check your username and recovery key.")
                db.execute(
                    "DELETE FROM sessions WHERE owner=(SELECT id FROM users WHERE handle=?)",
                    (handle,),
                )
        user = db.execute("SELECT * FROM users WHERE handle=?", (handle,)).fetchone()
        token = secrets.token_urlsafe(32)
        db.execute(
            "DELETE FROM sessions WHERE expires<=? OR token=?",
            (now(), digest(request.cookies.get(cookie(), ""))),
        )
        db.execute(
            "INSERT INTO sessions VALUES (?,?,?)", (digest(token), user["id"], now() + LIFETIME)
        )
        db.execute(
            "DELETE FROM sessions WHERE owner=? AND rowid NOT IN (SELECT rowid FROM sessions WHERE owner=? ORDER BY rowid DESC LIMIT 8)",
            (user["id"], user["id"]),
        )
    response.set_cookie(
        cookie(),
        token,
        httponly=True,
        secure=cookie().startswith("__Host-"),
        samesite="lax",
        max_age=LIFETIME,
    )
    return dict(user=public(user), recovery=recovery)


@router.post("/logout")
def logout(request: Request, response: Response):
    with database() as db:
        db.execute(
            "DELETE FROM sessions WHERE token=?", (digest(request.cookies.get(cookie(), "")),)
        )
    response.delete_cookie(cookie(), secure=cookie().startswith("__Host-"), httponly=True)
    return {"user": None}


@router.post("/account/delete")
def delete(data: Confirm, request: Request, response: Response):
    user = session(request)
    with password_slot(request):
        if not matches(data.password.get_secret_value(), user["password"]):
            raise HTTPException(401, "Check your password.")
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        current = db.execute(
            "SELECT * FROM users WHERE id=? AND password=?", (user["id"], user["password"])
        ).fetchone()
        if not current:
            raise HTTPException(401, "Sign in again.")
        if current["state"] not in FINAL or current["checkout_until"] > now():
            raise HTTPException(
                409, "Cancel your subscription and wait for it to end before deleting your account."
            )
        db.execute("DELETE FROM users WHERE id=?", (user["id"],))
    response.delete_cookie(cookie(), secure=cookie().startswith("__Host-"), httponly=True)
    return {"user": None}


def snapshot(result):
    # Findings, filenames, OCR, metadata and source rows can contain private content.
    metrics = {
        k: v
        for k, v in result["metrics"]
        if k
        in {
            "Resolution",
            "Format",
            "Changed area",
            "Overlap",
            "Words",
            "Pages",
            "Characters",
            "Source files",
            "Lines",
            "Languages",
        }
    }
    for field in ("changes", "word_changes"):
        for key, value in (result.get(field) or {}).items():
            if key in {"added", "removed", "modified"} and type(value) is int:
                metrics[key.title()] = str(value)
    probe = result.get("image_probe")
    if probe:
        metrics["Detector"] = probe["model"]
        metrics["Review"] = (
            "Abstained"
            if probe["flag"] is None
            else ("Suggested" if probe["flag"] else "Inconclusive")
        )
    return dict(kind=result["kind"], title=result["title"], metrics=metrics)


def save(request, owner, result):
    user = session(request, False)
    if not user or owner != user["id"]:
        return False
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        count = db.execute("SELECT count(*) FROM scans WHERE owner=?", (owner,)).fetchone()[0]
        if count >= capacity(user):
            return False
        db.execute(
            "INSERT INTO scans(owner,created,data) VALUES(?,?,?)",
            (owner, now(), json.dumps(snapshot(result))),
        )
    return True


@router.get("/history")
def history(request: Request):
    user = session(request)
    with database() as db:
        rows = db.execute(
            "SELECT id,created,data FROM scans WHERE owner=? ORDER BY id DESC", (user["id"],)
        ).fetchall()
    return [dict(id=r["id"], created=r["created"], **json.loads(r["data"])) for r in rows]


@router.post("/history/delete/{item}")
def remove(item: int, request: Request):
    user = session(request)
    with database() as db:
        db.execute("DELETE FROM scans WHERE owner=? AND (id=? OR ?=0)", (user["id"], item, item))
    return {"ok": True}
