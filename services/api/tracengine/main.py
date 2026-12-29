import asyncio
import base64
import json
import os
import sqlite3
import sys
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import accounts, billing
from .core import MAX_FILE, MIB

app = FastAPI(title="Tracengine", version="0.8.0", docs_url=None, redoc_url=None)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=os.getenv("TRACENGINE_HOSTS", "localhost,127.0.0.1,testserver").split(","),
)
WEB = Path(__file__).resolve().parents[3] / "apps/web/out"
MODEL = os.getenv("TRACENGINE_MODEL") == "1"
V3 = os.getenv("TRACENGINE_V3") == "1"
V4 = os.getenv("TRACENGINE_V4") == "1"
V5 = os.getenv("TRACENGINE_V5") == "1"
V6 = os.getenv("TRACENGINE_V6") == "1"
V61 = os.getenv("TRACENGINE_V61") == "1"
SLOTS = asyncio.Semaphore(1 if MODEL or V3 or V4 or V5 or V6 or V61 else 2)


WORKER = os.getenv("TRACENGINE_SCANNER_ONLY") == "1"
if not WORKER:
    app.include_router(accounts.router)
    app.include_router(billing.router)


@app.exception_handler(RequestValidationError)
async def invalid_body(request, exc):
    return JSONResponse({"detail": "Check the submitted fields."}, 422)


@app.exception_handler(sqlite3.Error)
async def storage_error(request, exc):
    return JSONResponse({"detail": "Account storage is unavailable."}, 503)


@app.middleware("http")
async def headers(request: Request, call_next):
    path = request.url.path
    if WORKER and path not in ("/api/health", "/internal/scan"):
        return JSONResponse({"detail": "Not found."}, 404)
    if request.method == "POST":
        webhook = path == "/api/billing/webhook"
        internal = WORKER and path == "/internal/scan"
        origin = request.headers.get("origin")
        try:
            mismatch = origin and (
                urlsplit(origin).netloc != request.headers.get("host")
                or (os.getenv("TRACENGINE_SECURE") == "1" and urlsplit(origin).scheme != "https")
            )
        except ValueError:
            mismatch = True
        if not (webhook or internal) and (mismatch or request.headers.get("x-tracengine") != "1"):
            return JSONResponse({"detail": "Use the same-origin scan form."}, 403)
        maximum = (
            48 * MIB
            if internal
            else 32 * MIB
            if path == "/api/scans"
            else 256 * 1024
            if webhook
            else 4096
        )
        length = request.headers.get("content-length", "")
        if (
            not length.isdecimal()
            or len(length) > 9
            or int(length) > maximum
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse({"detail": "Check the request size and Content-Length."}, 413)
    response = await call_next(request)
    response.headers.update(
        {
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        }
    )
    return response


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model_enabled": MODEL,
        "version": app.version,
        "image_v3": V3,
        "image_v4": V4,
        "image_v5": V5,
        "image_v6": V6,
        "image_v61": V61,
    }


async def job(payload):
    env = {
        key: val
        for key, val in os.environ.items()
        if key
        in {
            "PATH",
            "SYSTEMROOT",
            "SystemRoot",
            "WINDIR",
            "TEMP",
            "TMP",
            "TMPDIR",
            "HOME",
            "USERPROFILE",
            "TRACENGINE_MODEL_DIR",
            "TRACENGINE_PDF_ROOTS",
            "TESSDATA_PREFIX",
            "TRACENGINE_DEBUG",
            "SSL_CERT_FILE",
        }
    }
    if payload.get("repo") and os.getenv("TRACENGINE_HTTPS_PROXY"):
        env["TRACENGINE_HTTPS_PROXY"] = os.environ["TRACENGINE_HTTPS_PROXY"]
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
        HF_HUB_OFFLINE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    p = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "tracengine.worker",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=None if env.get("TRACENGINE_DEBUG") == "1" else asyncio.subprocess.DEVNULL,
        env=env,
    )
    try:
        out, _ = await asyncio.wait_for(p.communicate(json.dumps(payload).encode()), timeout=45)
    except TimeoutError:
        raise HTTPException(504, "Scan timed out. Try a smaller file.") from None
    finally:
        if p.returncode is None:
            p.kill()
            await p.wait()
    if p.returncode or not out:
        raise HTTPException(422, "Scan stopped before completion. Try a smaller input.")
    result = json.loads(out)
    if "error" in result:
        raise HTTPException(422, result["error"])
    return result


@app.post("/api/scans")
async def scan(request: Request):
    if os.getenv("TRACENGINE_TUNNEL") == "1":
        accounts.limit(request, "scans", 30, 60)
    owner = accounts.session(request) if request.headers.get("x-save-summary") == "1" else None
    if owner and request.headers.get("x-account") != owner["handle"]:
        raise HTTPException(409, "Your account changed. Reload before saving.")
    if SLOTS.locked():
        raise HTTPException(429, "All local workers are busy. Try again shortly.")
    async with SLOTS:
        async with request.form(max_files=3, max_fields=5, max_part_size=2048) as form:
            kind = form.get("kind")
            repo = form.get("repo", "")
            threshold = form.get("threshold", "26")
            if kind not in ("image", "code", "document") or not isinstance(repo, str):
                raise HTTPException(422, "Select a valid scan type.")
            if not isinstance(threshold, str) or threshold not in {str(i) for i in range(5, 81)}:
                raise HTTPException(422, "Tolerance must be between 5 and 80.")
            detector = form.get("detector", "v2")
            enabled = {"v2": True, "v3": V3, "v4": V4, "v5": V5, "v6": V6, "v6.1": V61}
            if (
                not isinstance(detector, str)
                or not enabled.get(detector)
                or (detector != "v2" and (kind != "image" or form.get("estimate") != "1"))
            ):
                raise HTTPException(422, "Select an enabled detector for an opted-in image scan.")
            payload = dict(
                detector=detector,
                kind=kind,
                repo=repo.strip(),
                threshold=int(threshold),
                estimate=form.get("estimate") == "1",
                model=MODEL and kind == "image" and detector == "v2",
            )
            for key in ["file", "reference", "trace"]:
                field = form.get(key)
                if field is None:
                    continue
                if (
                    not isinstance(field, UploadFile)
                    or len(form.getlist(key)) != 1
                    or not field.filename
                ):
                    raise HTTPException(422, "Invalid file field.")
                limit = MIB if key == "trace" else MAX_FILE
                if not field.size or field.size > limit:
                    raise HTTPException(413, f"Use a nonempty file up to {limit // MIB} MiB.")
                name = field.filename.replace(chr(92), "/").split("/")[-1]
                payload[key] = [name, base64.b64encode(await field.read()).decode()]
        result = await dispatch(payload)
        if owner:
            try:
                result["saved"] = accounts.save(request, owner["id"], result)
            except sqlite3.Error:
                result["saved"] = False
        return result


async def dispatch(payload):
    if os.getenv("TRACENGINE_ISOLATED") != "1":
        return await job(payload)
    # Fetch only from allowlisted GitHub hosts. Parse untrusted files on the private service.
    if payload["repo"]:
        from .core import Invalid
        from .github import snapshot

        if payload["kind"] != "code" or "file" in payload:
            raise HTTPException(422, "Provide one file or one GitHub repository.")
        try:
            data, revision, msg = await run_in_threadpool(snapshot, payload["repo"])
        except Invalid as exc:
            raise HTTPException(422, str(exc)) from exc
        payload.update(
            repo="", file=["repo.zip", base64.b64encode(data).decode()], snapshot=[revision, msg]
        )
    try:
        async with httpx.AsyncClient(timeout=48, trust_env=False) as client:
            res = await client.post("http://scanner:8000/internal/scan", json=payload)
        if res.status_code in (422, 504):
            raise HTTPException(res.status_code, res.json()["detail"])
        res.raise_for_status()
        return res.json()
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise HTTPException(503, "The scan service is busy. Please retry.") from exc


if WORKER:

    @app.post("/internal/scan")
    async def internal_scan(request: Request):
        async with SLOTS:
            return await job(await request.json())


if WEB.is_dir() and not WORKER:
    app.mount("/", StaticFiles(directory=WEB, html=True))
