"""
MiraNote -- Accounts API (port 8007)

Users, sessions, subscriptions and the AI usage ledger (design
docs/specs/2026-11-06-accounts-and-subscriptions-design.md). Steps 1-2
of api #95: the schema, the service around it, and Sign in with Apple with
our own tokens (auth.py). Step 3: entitlements and the AI usage ledger
(usage.py, caps in quotas.py) and the daily cost budgets (budget.py).
Step 5: subscription sync and App Store
Server Notifications (subscriptions.py, Apple's side in appstore.py).
Step 6: account deletion (DELETE /me in auth.py) and the purge and
retention jobs (purge.py), run here a minute after start, then every
hour. Step 8: taste events and their switch (taste.py), off unless
TASTE_EVENTS_ENABLED=1. api #41: the shared beta token reserves and is
daily-capped too (/usage/reserve_beta, caps in budget.py) while the AI
services run with METER_BETA_TOKENS on. api #160: the internal tooling
token reserves through the same route under the same switch, under its
own daily cap. Collaboration v0 (api #174):
shared collections, members, invite links and join (sharing.py); api
#175: shared pages and files on R2 (sharing_pages.py, storage.py), whose
unused files the hourly pass deletes (purge.py); api #176: the sync feed
(sharing_sync.py), whose old changes the hourly pass prunes; api #178:
reports, blocks and suspension (sharing_safety.py), the moderation
webhook (sharing_webhook.py), retried by the hourly pass; api #179:
the share link's web page, robots.txt and the universal-link file, on
the share host only (share_site.py).

    GET /health -> {"status", "db"}; 503 when the database does not answer
    /auth/*, /.well-known/jwks.json, /me, DELETE /me -> see auth.py
    /usage/reserve, /usage/reserve_beta, /usage/settle (internal),
        /me/usage -> see usage.py
    /subscriptions/sync, /appstore/notifications -> see subscriptions.py
    /events, /me/preferences -> see taste.py
    /shared/* -> see sharing.py, sharing_pages.py, sharing_sync.py and
        sharing_safety.py
    /s/{token}, /robots.txt, /.well-known/apple-app-site-association
        (share host only) -> see share_site.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import apple
import appstore
import auth
import budget
import config
import db
import purge
import share_site
import sharing
import sharing_pages
import sharing_safety
import sharing_sync
import sharing_webhook
import storage
import subscriptions
import taste
import tokens
import usage

log = logging.getLogger("accounts")

# Attributes every LogRecord has; anything else was passed through `extra`.
_RECORD_FIELDS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line: ts (UTC), level, logger, msg and the
    `extra` fields."""

    converter = time.gmtime

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _RECORD_FIELDS:
                entry[key] = value
        if record.exc_info:
            # The type only: exception messages can carry SQL parameters.
            entry["error"] = record.exc_info[0].__name__
        return json.dumps(entry, default=str)


def _setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("accounts")
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    root.propagate = False


_setup_logging()


# Tests swap in an httpx.MockTransport serving a fake Apple (keys, token
# and revoke endpoints).
APPLE_TRANSPORT = None
# The same for the moderation webhook (a fake Discord, api #178).
WEBHOOK_TRANSPORT = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create the engine and probe the database once, so the log says at
    startup whether it is reachable. The service still starts when it is not
    (Neon may be waking up); /health answers 503 until it is."""
    app.state.internal_secret = config.internal_secret()
    app.state.share_link_key = config.share_link_key()
    app.state.share_limits = sharing.Limits()
    # None without SHARING_REPORT_WEBHOOK_URL: reports are only stored.
    # A URL that is not https stops startup here.
    app.state.report_webhook = sharing_webhook.from_config(WEBHOOK_TRANSPORT)
    app.state.share_site = share_site.from_config()
    app.state.budgets = budget.from_env()
    app.state.beta_caps = budget.beta_caps_from_env()
    app.state.tooling_caps = budget.tooling_caps_from_env()
    app.state.taste_events_enabled = config.taste_events_enabled()
    # {} = no budget; so the log shows whether the kill switch is armed.
    log.info("daily budgets", extra={"budgets": {k: str(v) for k, v in sorted(app.state.budgets.items())}})
    log.info("beta daily caps", extra={"beta_caps": dict(sorted(app.state.beta_caps.items()))})
    log.info("tooling daily caps", extra={"tooling_caps": dict(sorted(app.state.tooling_caps.items()))})
    app.state.signer = tokens.Signer(config.signing_key_pem(), config.previous_public_key_pem())
    app.state.engine = db.create_engine(config.database_url())
    app.state.apple_keys = apple.AppleKeys(httpx.AsyncClient(timeout=5, transport=APPLE_TRANSPORT))
    app.state.apple_revoker = apple.revoker_from_config(httpx.AsyncClient(timeout=5, transport=APPLE_TRANSPORT))
    app.state.appstore = appstore.from_config()
    # None without the R2 settings: the file routes answer 503.
    app.state.storage = storage.from_config()
    ok = await db.ping(app.state.engine, config.HEALTH_DB_TIMEOUT_SECONDS)
    log.info("startup", extra={"db": "ok" if ok else "unreachable"})
    purge_task = asyncio.create_task(
        purge.run_forever(app.state.engine, app.state.storage, app.state.report_webhook)
    )
    try:
        yield
    finally:
        purge_task.cancel()
        await app.state.engine.dispose()
        await app.state.apple_revoker.aclose()
        await app.state.apple_keys.aclose()
        await app.state.appstore.aclose()
        if app.state.report_webhook is not None:
            await app.state.report_webhook.aclose()


# No /docs, /redoc or /openapi.json: there is no beta gate in front of this
# service, and the other services serve theirs only behind it.
app = FastAPI(
    title="MiraNote Accounts",
    version="0.1.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


# No beta gate: every route proves its caller itself (an Apple identity
# token, one of our refresh tokens, current_user, or Apple's signature on
# a notification), and the shared beta token would collide with our own
# Bearer tokens. The internal /usage routes check a shared secret instead
# (usage.py). Starlette makes the
# last-added middleware the outermost: CORS -> request log -> route.
app.include_router(auth.router)
app.include_router(usage.router)
app.include_router(subscriptions.router)
app.include_router(taste.router)
# 300 calls a minute per user across /shared/* (design 6.5, api #176); the
# public preview counts per IP instead.
_SHARED_CALLS = [Depends(sharing.count_call)]
app.include_router(sharing.router, dependencies=_SHARED_CALLS)
app.include_router(sharing.public_router)
app.include_router(sharing_pages.router, dependencies=_SHARED_CALLS)
app.include_router(sharing_sync.router, dependencies=_SHARED_CALLS)
app.include_router(sharing_safety.router, dependencies=_SHARED_CALLS)
app.add_exception_handler(sharing.ShareError, sharing.share_error_handler)
# The share link's page, robots.txt and the universal-link file (api #179):
# public, on the share host only, counted per IP like the preview.
app.include_router(share_site.router)


@app.exception_handler(RequestValidationError)
async def _invalid_request(request: Request, exc: RequestValidationError):
    """/shared/* answers {"reason", "detail"} for a body that does not
    parse too (design 6.2); every other route keeps FastAPI's answer."""
    if request.url.path.startswith("/shared/"):
        return sharing.invalid_request(exc)
    return await request_validation_exception_handler(request, exc)


# The JSON preview and join, and the share page (api #179).
_TOKEN_PATHS = ("/shared/links/", "/s/")


def _loggable_path(path: str) -> str:
    """The path without an invite token: a token is a working link."""
    for prefix in _TOKEN_PATHS:
        if path.startswith(prefix):
            _, slash, rest = path[len(prefix):].partition("/")
            return prefix + "{token}" + slash + rest
    return path


# Logs method, path, status and time only. Never the body, the headers or
# the query string: they carry identity tokens, refresh tokens and Apple's
# signed payloads. Nor an invite token in a /shared/links/ or /s/ path
# (_loggable_path). uvicorn's own access log (which prints the query string
# and the path) is turned off in run.sh for the same reason.
@app.middleware("http")
async def _log_request(request: Request, call_next):
    started = time.monotonic()
    response = await call_next(request)
    log.info(
        "request",
        extra={
            "method": request.method,
            "path": _loggable_path(request.url.path),
            "status": response.status_code,
            "ms": round((time.monotonic() - started) * 1000),
        },
    )
    return response


_CORS_ORIGINS = [
    o.strip() for o in os.getenv("CORS_ALLOW_ORIGIN", "*").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    ok = await db.ping(app.state.engine, config.HEALTH_DB_TIMEOUT_SECONDS)
    if ok:
        return {"status": "ok", "db": "ok"}
    return JSONResponse({"status": "error", "db": "unreachable"}, status_code=503)
