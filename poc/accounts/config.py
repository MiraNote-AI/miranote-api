"""Configuration for the accounts service.

Everything comes from the environment. poc/accounts/.env is loaded by
absolute path so the service finds it whatever the working directory is;
existing environment variables win.
"""

from __future__ import annotations

import os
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
