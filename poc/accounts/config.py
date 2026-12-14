"""Configuration for the accounts service.

Everything comes from the environment. poc/accounts/.env is loaded by
absolute path so the service finds it whatever the working directory is;
existing environment variables win.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent

load_dotenv(HERE / ".env")

# How long /health waits for `SELECT 1`. A Neon Free compute suspended after
# 5 minutes idle answers its first query 0.3-0.5 s late (design 8.2).
HEALTH_DB_TIMEOUT_SECONDS = float(os.getenv("ACCOUNTS_HEALTH_DB_TIMEOUT") or 5)


def database_url() -> str:
    """The Postgres URL. Required, no default: a service that silently fell
    back to some other database would be worse than one that does not start.

    Read per call, not at import, so tests and Alembic see the environment
    they set up.
    """
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set -- put it in poc/accounts/.env (see README.md)"
        )
    return url


# Sign in with Apple (design 3.1). The identity token's `aud` is the app's
# bundle id; `sub` is scoped to the developer team, so users are keyed by
# (team, sub) and the team id is stored with every user (design 3.4).
APPLE_BUNDLE_ID = os.getenv("APPLE_BUNDLE_ID") or "ai.miranote.app"
APPLE_TEAM_ID = os.getenv("APPLE_TEAM_ID") or "W7U365VR4U"

# The Sign in with Apple key (.p8, Certificates, Identifiers & Profiles >
# Keys) that signs the client secret for the code exchange and revoke at
# deletion (design 7.1). Optional: without it DELETE /me still deletes the
# account and answers 503, saying Apple was not told.
APPLE_SIWA_KEY_PATH = os.getenv("APPLE_SIWA_KEY_PATH", "").strip()
APPLE_SIWA_KEY_ID = os.getenv("APPLE_SIWA_KEY_ID", "").strip()


def signing_key_pem() -> str:
    """PEM of the EC P-256 private key that signs our access tokens.
    Required, like DATABASE_URL: a service that made up its own key would
    sign tokens nothing else can verify after a restart."""
    pem = os.environ.get("ACCOUNTS_SIGNING_KEY", "").strip()
    if not pem:
        raise RuntimeError(
            "ACCOUNTS_SIGNING_KEY is not set -- put it in poc/accounts/.env (see README.md)"
        )
    return pem


def previous_public_key_pem() -> str:
    """PEM of the public key that signed tokens before the last rotation, or
    "". It stays in the JWKS and is still accepted for one access-token
    lifetime after a rotation (design 3.2)."""
    return os.environ.get("ACCOUNTS_PREVIOUS_PUBLIC_KEY", "").strip()


def internal_secret() -> str:
    """Shared secret the AI services send in X-Internal-Secret to
    /usage/reserve and /usage/settle. Required: without it the AI services
    could not meter, and an empty secret must never match."""
    secret = os.environ.get("ACCOUNTS_INTERNAL_SECRET", "").strip()
    if not secret:
        raise RuntimeError(
            "ACCOUNTS_INTERNAL_SECRET is not set -- put it in poc/accounts/.env (see README.md)"
        )
    return secret


# Invite links of shared collections (collaboration design 6.3): a token
# is base64url(link_id || HMAC-SHA256(SHARE_LINK_KEY, link_id)[:16]), so
# nothing secret is stored and any token can be rebuilt from its link id.
SHARE_LINK_KEY_MIN_LENGTH = 32


def share_link_key() -> bytes:
    """The HMAC key of invite-link tokens. Required, like
    ACCOUNTS_SIGNING_KEY: a service that made up its own key would answer
    404 for every link it handed out before a restart. Rotating it kills
    every link at once (the emergency switch). Errors never quote it."""
    key = os.environ.get("SHARE_LINK_KEY", "").strip()
    if not key:
        raise RuntimeError("SHARE_LINK_KEY is not set -- put it in poc/accounts/.env (see README.md)")
    if len(key) < SHARE_LINK_KEY_MIN_LENGTH:
        raise RuntimeError(
            "SHARE_LINK_KEY is shorter than {} characters -- make one as README.md says".format(
                SHARE_LINK_KEY_MIN_LENGTH
            )
        )
    return key.encode()


# The R2 bucket of shared files (collaboration design 6.4, api #175):
# the bucket's S3 endpoint for the `us` jurisdiction
# (https://<account_id>.us.r2.cloudflarestorage.com), the bucket, and a
# token scoped to it (Object Read & Write). Optional: without all four the
# file routes answer 503 storage_unavailable and the rest of the service
# runs (storage.from_config).
R2_SETTINGS = ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")


def r2_settings() -> Optional[dict]:
    """The four R2 settings, or None when any is unset. Read per call.
    Never logs or returns a value in an error."""
    values = {name: os.getenv(name, "").strip() for name in R2_SETTINGS}
    if not all(values.values()):
        return None
    return {
        "endpoint": values["R2_ENDPOINT"],
        "bucket": values["R2_BUCKET"],
        "access_key_id": values["R2_ACCESS_KEY_ID"],
        "secret_access_key": values["R2_SECRET_ACCESS_KEY"],
    }


# The moderation webhook of shared-collection reports (collaboration
# design 11, Q15; api #178): a Discord webhook URL of a private channel.
# Optional: without it reports are stored and nothing is posted. The URL
# holds the webhook's token, so it is never logged or quoted in an error.
def report_webhook_url() -> Optional[str]:
    """SHARING_REPORT_WEBHOOK_URL, or None when unset. Read per call.
    RuntimeError, without the value, when it is not an https URL: a typo
    would otherwise drop every post, or send reports in clear text."""
    url = os.getenv("SHARING_REPORT_WEBHOOK_URL", "").strip()
    if not url:
        return None
    if not url.startswith("https://") or len(url) <= len("https://"):
        raise RuntimeError("SHARING_REPORT_WEBHOOK_URL is not an https URL -- see README.md (Sharing API, Reports)")
    return url


# The share link's web page (collaboration design 8, api #179): the host
# it answers on, where Get MiraNote leads, the address Report writes to,
# and the app ids in the universal-link file. All optional, with these
# defaults. SHARE_INSTALL_URL is TestFlight or the beta form in January,
# the App Store later; until it is set, the button leads to the website.
# SHARE_APP_IDS lists more than one TEAMID.bundle id while the app moves
# to another team (design 8.5); by default it is APPLE_TEAM_ID and
# APPLE_BUNDLE_ID.
SHARE_HOST_DEFAULT = "share.miranote.app"
SHARE_INSTALL_URL_DEFAULT = "https://miranote.app/"
SHARE_SAFETY_EMAIL_DEFAULT = "safety@miranote.app"  # Q15, the privacy policy
_EMAIL = re.compile(r"[^@\s<>\"']+@[^@\s<>\"']+\.[A-Za-z]{2,}")
_APP_ID = re.compile(r"[A-Z0-9]{10}\.[A-Za-z0-9.-]+")


def share_site_settings() -> dict:
    """The share page's settings, read per call. Raises RuntimeError for a
    value that cannot be right: an install URL that is not https, a safety
    address that is not one address, an app id that is not TEAMID.bundle."""
    host = (os.getenv("SHARE_HOST", "").strip() or SHARE_HOST_DEFAULT).lower().rstrip(".")
    if not host or "/" in host or ":" in host:
        raise RuntimeError("SHARE_HOST must be a host name such as share.miranote.app, no scheme or port")
    install_url = os.getenv("SHARE_INSTALL_URL", "").strip() or SHARE_INSTALL_URL_DEFAULT
    if not install_url.startswith("https://") or any(c.isspace() for c in install_url):
        raise RuntimeError("SHARE_INSTALL_URL must be an https:// URL (README.md, Share page)")
    safety_email = os.getenv("SHARE_SAFETY_EMAIL", "").strip() or SHARE_SAFETY_EMAIL_DEFAULT
    if not _EMAIL.fullmatch(safety_email):
        raise RuntimeError("SHARE_SAFETY_EMAIL must be one email address")
    app_ids = [a.strip() for a in os.getenv("SHARE_APP_IDS", "").split(",") if a.strip()]
    if not app_ids:
        app_ids = ["{}.{}".format(APPLE_TEAM_ID, APPLE_BUNDLE_ID)]
    for app_id in app_ids:
        if not _APP_ID.fullmatch(app_id):
            raise RuntimeError("SHARE_APP_IDS must list TEAMID.bundle.id values, comma-separated")
    return {"host": host, "install_url": install_url, "safety_email": safety_email, "app_ids": app_ids}


# Tier 2 taste events (design 4.2). POST /events answers 404 unless this is
# 1, so nothing is collected before the privacy policy and App Privacy
# label say so.
def taste_events_enabled() -> bool:
    return os.getenv("TASTE_EVENTS_ENABLED", "").strip() == "1"


# App Store (design 5). All optional: without them the service still starts
# and /subscriptions/sync and /appstore/notifications answer 503.
#
# Every signed transaction, renewal info and notification must chain to
# Apple's root certificate: AppleRootCA-G3.cer from
# https://www.apple.com/certificateauthority/, committed in certs/ as PEM
# (`openssl x509 -inform DER`) and pinned by the SHA-256 of Apple's DER
# file (appstore.from_config checks it at startup). No setting replaces
# it; the tests patch these two names (tests/fake_appstore.py).
# APPSTORE_APP_APPLE_ID is the app's numeric Apple ID in App Store Connect;
# Production notifications must carry it.
APPLE_ROOT_CERT_PATH = HERE / "certs" / "AppleRootCA-G3.pem"
APPLE_ROOT_CERT_SHA256 = "63343abfb89a6a03ebb57e9b3f5fa7be7c4f5c756f3017b3a8c488c3653e9179"


def appstore_app_apple_id() -> Optional[int]:
    value = os.getenv("APPSTORE_APP_APPLE_ID", "").strip()
    return int(value) if value else None


# OCSP revocation checks of the signing chain, against Apple. Off only in
# the tests, whose locally made certificates have no OCSP responder.
def appstore_online_checks() -> bool:
    return os.getenv("APPSTORE_ONLINE_CHECKS", "1").strip() != "0"


# The In-App Purchase key (.p8) for the App Store Server API: Set App Account
# Token at sync (5.3) and the backfill command (5.5). Without it a sync still
# links the chain, but Apple keeps the old token until a support fix.
APPSTORE_KEY_PATH = os.getenv("APPSTORE_KEY_PATH", "").strip()
APPSTORE_KEY_ID = os.getenv("APPSTORE_KEY_ID", "").strip()
APPSTORE_ISSUER_ID = os.getenv("APPSTORE_ISSUER_ID", "").strip()
