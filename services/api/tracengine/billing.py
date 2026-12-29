"""Hosted Razorpay subscriptions. Payment state only comes from the provider."""

import hashlib
import hmac
import json
import os
import re
from threading import Lock
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from .accounts import FINAL, database, limit, now, public, session

router = APIRouter(prefix="/api/billing")
locks = [Lock() for _ in range(64)]
CYCLES = 12


def config():
    return tuple(
        os.getenv("RAZORPAY_" + key, "").strip()
        for key in ("KEY_ID", "KEY_SECRET", "PLAN_ID", "WEBHOOK_SECRET")
    )


def price():
    return int(os.getenv("TRACENGINE_PRO_PAISE") or "19900")


@router.get("/plan")
def plan():
    return dict(
        enabled=all(config()),
        paise=price(),
        cycles=CYCLES,
        test=config()[0].startswith("rzp_test_"),
    )


def provider(path, body=None):
    key, secret, _, _ = config()
    try:
        response = httpx.request(
            "GET" if body is None else "POST",
            "https://api.razorpay.com/v1/" + path,
            auth=(key, secret),
            json=body,
            timeout=9,
            trust_env=False,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError
        return data
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(
            502, "Billing could not be confirmed. Refresh status before trying again."
        ) from exc


def sync(user, sub, cancelled=False):
    sid = sub.get("id", "")
    state = sub.get("status")
    if (
        not re.fullmatch("sub_[A-Za-z0-9]+", sid)
        or sub.get("plan_id") != config()[2]
        or state
        not in {
            "created",
            "authenticated",
            "active",
            "pending",
            "halted",
            "paused",
            "cancelled",
            "completed",
            "expired",
        }
        or (user["state"] not in FINAL and sid != user["subscription"])
    ):
        raise HTTPException(502, "Unexpected subscription details.")
    end = int(sub.get("current_end") or 0) if sub.get("paid_count", 0) > 0 else 0
    cancelling = state not in FINAL and (
        cancelled or (user["subscription"] == sid and user["cancelling"])
    )
    with database() as db:
        db.execute(
            "UPDATE users SET subscription=?,state=?,paid_until=?,cancelling=?,checkout_until=0 WHERE id=?",
            (sid, state, end, int(cancelling), user["id"]),
        )
        return db.execute("SELECT * FROM users WHERE id=?", (user["id"],)).fetchone()


def operate(uid, action, expected=None):
    if not all(config()):
        raise HTTPException(503, "Subscriptions are not configured on this server.")
    # One coordinator process. Re-read after acquiring the account lock for duplicate clicks.
    with locks[int(uid[:2], 16) % len(locks)]:
        with database() as db:
            user = db.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        if not user or (expected and user["subscription"] != expected):
            return {"user": None}
        sub = None
        if user["subscription"] and user["state"] not in FINAL:
            path = "subscriptions/" + user["subscription"]
            sub = provider(path)
            user = sync(user, sub)
            if action == "cancel" and user["state"] not in FINAL and not user["cancelling"]:
                deferred = user["state"] == "active"
                user = sync(
                    user, provider(path + "/cancel", {"cancel_at_cycle_end": deferred}), deferred
                )
        if action == "checkout":
            if user["state"] in FINAL:
                if user["paid_until"] > now() and user["state"] == "completed":
                    raise HTTPException(409, "Your current term is still active.")
                plan_id = config()[2]
                details = provider("plans/" + plan_id)
                item = details.get("item", {})
                if (
                    details.get("id") != plan_id
                    or details.get("period") != "monthly"
                    or details.get("interval") != 1
                    or item.get("currency") != "INR"
                    or item.get("amount") != price()
                ):
                    raise HTTPException(
                        503, "The checkout plan does not match the displayed price."
                    )
                with database() as db:
                    if not db.execute(
                        "UPDATE users SET checkout_until=? WHERE id=? AND checkout_until<=? AND state=?",
                        (now() + 90, uid, now(), user["state"]),
                    ).rowcount:
                        raise HTTPException(409, "Checkout is starting. Retry in 90 seconds.")
                sub = provider(
                    "subscriptions",
                    dict(
                        plan_id=plan_id,
                        total_count=CYCLES,
                        quantity=1,
                        customer_notify=1,
                        expire_by=now() + 86400,
                        notes={"account": uid},
                    ),
                )
                user = sync(user, sub)
            if user["state"] == "created":
                url = sub.get("short_url", "")
                parsed = urlsplit(url)
                if parsed.scheme != "https" or parsed.netloc not in {"rzp.io", "razorpay.com"}:
                    raise HTTPException(502, "Checkout link unavailable. Refresh your status.")
                return {"user": public(user), "url": url}
        return {"user": public(user)}


@router.post("/webhook")
async def webhook(request: Request):
    raw = await request.body()
    secret = config()[3]
    signature = request.headers.get("x-razorpay-signature", "")
    if not secret or not hmac.compare_digest(
        hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest().encode(), signature.encode()
    ):
        raise HTTPException(403, "Invalid signature.")
    try:
        sid = json.loads(raw).get("payload", {}).get("subscription", {}).get("entity", {}).get("id")
    except (ValueError, AttributeError) as exc:
        raise HTTPException(400, "Malformed event.") from exc
    if isinstance(sid, str):
        with database() as db:
            row = db.execute("SELECT id FROM users WHERE subscription=?", (sid,)).fetchone()
        # Re-read current state, even for duplicate and out-of-order events.
        if row:
            await run_in_threadpool(operate, row["id"], "refresh", sid)
    return {"ok": True}


@router.post("/{action}")
def billing(action: str, request: Request):
    if action not in ("checkout", "refresh", "cancel"):
        raise HTTPException(404)
    user = session(request)
    limit(request, "billing", 20, 300)
    return operate(user["id"], action)
