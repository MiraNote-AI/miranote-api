"""Shared fixtures. Every test here runs against a real Postgres -- never
SQLite (design 8.1) -- and never the network beyond it.

The database comes from ACCOUNTS_TEST_DATABASE_URL, deliberately not
DATABASE_URL: these tests drop and recreate every table, so a shell that has
sourced the service's own .env must not point them at a real database.
Locally (README.md "Tests"): a throwaway Postgres 17 in Docker or Homebrew.
In CI: the postgres:17 service container of .github/workflows/accounts.yml.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any, List

import pytest

POC_DIR = Path(__file__).resolve().parent.parent
if str(POC_DIR) not in sys.path:
    sys.path.insert(0, str(POC_DIR))

TEST_URL = os.environ.get("ACCOUNTS_TEST_DATABASE_URL", "").strip()
if not TEST_URL:
    raise pytest.UsageError(
        "ACCOUNTS_TEST_DATABASE_URL is not set -- the accounts tests need a "
        "throwaway Postgres (see poc/accounts/README.md, Tests)"
    )
os.environ["DATABASE_URL"] = TEST_URL


def new_ec_key_pem() -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    return (
        ec.generate_private_key(ec.SECP256R1())
        .private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        .decode()
    )


# A throwaway signing key for this run; tests that rotate set their own.
os.environ["ACCOUNTS_SIGNING_KEY"] = new_ec_key_pem()
os.environ.pop("ACCOUNTS_PREVIOUS_PUBLIC_KEY", None)
INTERNAL_SECRET = "test-internal-secret"
os.environ["ACCOUNTS_INTERNAL_SECRET"] = INTERNAL_SECRET
# The invite-link key for this run (api #174); tests that rotate set their own.
SHARE_LINK_KEY = "test-share-link-key-0123456789abcdef"
os.environ["SHARE_LINK_KEY"] = SHARE_LINK_KEY
# No real bucket, whatever the shell holds (api #175): the app starts
# without storage, and tests that need it install tests/fake_r2.py.
for _name in ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
    os.environ.pop(_name, None)
# Nor a real moderation webhook (api #178): reports are only stored, and
# tests that post install a fake Discord (tests/test_sharing_safety.py).
os.environ.pop("SHARING_REPORT_WEBHOOK_URL", None)

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from sqlalchemy import text  # noqa: E402
from sqlalchemy.pool import NullPool  # noqa: E402

import db  # noqa: E402

ACCOUNTS_TABLES = (
    "users", "sessions", "subscriptions", "app_store_notifications", "ai_usage", "app_attest_keys", "taste_events",
)
# Collaboration v0 (api #173, migration 0006).
SHARING_TABLES = (
    "shared_profiles", "shared_collections", "shared_members", "shared_links", "shared_pages", "shared_assets",
    "shared_changes", "shared_presence", "shared_reports", "shared_blocks", "shared_asset_deletions",
)
TABLES = ACCOUNTS_TABLES + SHARING_TABLES


def alembic_config() -> Config:
    return Config(str(POC_DIR / "alembic.ini"))


def run_sql(sql: str, **params: Any) -> List[Any]:
    """Run one statement in its own transaction; returns the rows, if any."""

    async def _run() -> List[Any]:
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            async with engine.begin() as conn:
                result = await conn.execute(text(sql), params)
                return list(result) if result.returns_rows else []
        finally:
            await engine.dispose()

    return asyncio.run(_run())


@pytest.fixture(scope="session")
def migrated():
    """The schema at head for the whole run, starting from an empty database."""
    cfg = alembic_config()
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    yield cfg


@pytest.fixture
def clean_db(migrated):
    """Empty tables for each test that writes rows."""
    run_sql("TRUNCATE {} CASCADE".format(", ".join(TABLES)))


@pytest.fixture(autouse=True)
def no_daily_budgets(monkeypatch):
    """No daily budget from the shell or from poc/accounts/.env (loaded by
    config at import): one set there would pause features under every test.
    test_budget.py sets its own."""
    for name in [n for n in os.environ if n.startswith("ACCOUNTS_DAILY_BUDGET_USD")]:
        monkeypatch.delenv(name)
