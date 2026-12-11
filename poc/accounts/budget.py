"""The cost kill switch (design 6.3).

Each feature can have a daily budget in USD, and all features together a
global one. /usage/reserve sums today's cost_usd from ai_usage (ok and
pending rows) and, once a budget is reached, answers 503 for everyone:

    {"reason": "service_paused", "feature", "resets_at", "detail"}

until the next UTC midnight, or until the budget is raised (restart).

    ACCOUNTS_DAILY_BUDGET_USD                 all features together
    ACCOUNTS_DAILY_BUDGET_USD_<FEATURE>       one feature: CHAT, EXPAND,
                                              IMAGE_GENERATE, IMAGE_EDIT,
                                              PHOTO_PUSH, MOOD, DESCRIBE,
                                              COLLECTIONS_ROUND, TRANSCRIBE

Unset or empty means no budget, so nothing changes until one is set. 0
pauses the feature at once.

- The day is the UTC calendar day (design 6.3): it resets at a known time
  and matches what `python budget.py` prints.
- A pending row counts at the estimate the AI service sent with reserve
  (ai_auth.COST_USD) until settle sets the real cost, so calls in flight
  and calls whose settle never arrives count too. Reserves of different
  users at the same moment can still each see the spend before the others'
  rows commit (the lock is per user), and overshoot by those calls: at
  most one per database connection (15 with SQLAlchemy's default pool).
- While the AI services run with METER_BETA_TOKENS on, the shared beta
  token reserves too, through /usage/reserve_beta, with rows tagged
  device_key_id='beta' instead of a user_id; this budget counts them the
  same as any other row (api #41). Off (their default), beta calls never
  reach this service.

    .venv/bin/python budget.py      today's spend per feature, with budgets

Beta daily caps (api #41, same file): a flat per-route request cap for the
shared beta token, independent of the USD kill switch above and of a
signed-in user's plan cap in quotas.py -- there is no user to carry a plan.

    BETA_DAILY_CAP_<FEATURE>   CHAT, EXPAND, IMAGE_GENERATE, IMAGE_EDIT,
                               PHOTO_PUSH, MOOD, DESCRIBE, COLLECTIONS_ROUND,
                               TRANSCRIBE; unset = the default below

Over the cap, /usage/reserve_beta answers 429 with the same shape a user
quota does: {"reason": "quota", "feature", "plan": "beta", "limit",
"resets_at"}. Counted the same way as a user cap (quotas.py): `ok` rows
and `pending` rows younger than PENDING_COUNTS_FOR, reset at the next UTC
midnight.

Tooling daily caps (api #160, same mechanism): the same flat per-route cap
for the internal tooling token (beta_auth.TOOLING_TOKENS), counted and
capped separately from the beta pool under its own device key so an eval
run neither spends testers' daily cap nor lands in their usage rows.

    TOOLING_DAILY_CAP_<FEATURE>   same features as above; unset = the
                                  default below
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
import sys
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Optional, Set, Tuple

from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncConnection

import config
import db
import quotas
from models import AiUsage

log = logging.getLogger("accounts.budget")

ai_usage = AiUsage.__table__

TOTAL = "total"
ENV_PREFIX = "ACCOUNTS_DAILY_BUDGET_USD"

# Tags a row made by the shared beta token (no user_id) instead of a device
# key (App Attest, 6.5) or a signed-in user.
BETA_DEVICE_KEY = "beta"
BETA_CAP_ENV_PREFIX = "BETA_DAILY_CAP"

# feature -> default daily request cap for the shared beta token (api #41):
# generous enough that real TestFlight usage never sees it, tight enough to
# bound a token pulled out of the IPA. Override with BETA_DAILY_CAP_<FEATURE>.
_DEFAULT_BETA_CAPS = {
    "chat": 500,
    "expand": 500,
    "image_generate": 50,
    "image_edit": 50,
    "photo_push": 20,
    "mood": 1000,
    "describe": 500,
    "collections_round": 100,
    "transcribe": 300,
}

# Tags a row made by the internal tooling token (api #160): STT eval scripts
# and the like, calling the deployed service directly.
TOOLING_DEVICE_KEY = "tooling"
TOOLING_CAP_ENV_PREFIX = "TOOLING_DAILY_CAP"

# feature -> default daily request cap for the tooling token. transcribe is
# generous because this is the token's actual use case (STT eval runs); the
# 2026-12-09 incident that prompted api #160 was about 2,750 calls in a day
# against the shared beta token's 300/day cap. Other features default low:
# nothing in the repo uses the tooling token for them yet. Override with
# TOOLING_DAILY_CAP_<FEATURE>.
_DEFAULT_TOOLING_CAPS = {
    "chat": 50,
    "expand": 50,
    "image_generate": 20,
    "image_edit": 20,
    "photo_push": 20,
    "mood": 50,
    "describe": 50,
    "collections_round": 50,
    "transcribe": 5000,
}

# (day, scope) pairs already logged, so a tripped budget logs once a day
# per process, not on every refused request.
_tripped: Set[Tuple[dt.date, str]] = set()


def from_env() -> Dict[str, Decimal]:
    """feature (or TOTAL) -> budget. Read once at startup; a malformed value
    or an unknown feature stops the service rather than running unbudgeted."""
    budgets = {}
    for name, value in os.environ.items():
        if name == ENV_PREFIX:
            scope = TOTAL
        elif name.startswith(ENV_PREFIX + "_"):
            scope = name[len(ENV_PREFIX) + 1:].lower()
        elif name.startswith(ENV_PREFIX):
            # A typo such as ACCOUNTS_DAILY_BUDGET_USDCHAT: refused below,
            # not skipped, or the service would run unbudgeted without a word.
            scope = name.lower()
        else:
            continue
        if not value.strip():
            continue
        if scope != TOTAL and scope not in quotas.METERED_FEATURES:
            raise RuntimeError("{}: unknown feature {!r}".format(name, scope))
        try:
            amount = Decimal(value.strip())
        except InvalidOperation:
            raise RuntimeError("{} is not a number: {!r}".format(name, value))
        if not amount.is_finite() or amount < 0:
            raise RuntimeError("{} must be 0 or more: {!r}".format(name, value))
        budgets[scope] = amount
    return budgets


def _caps_from_env(prefix: str, defaults: Dict[str, int]) -> Dict[str, int]:
    caps = {}
    for feature, default in defaults.items():
        name = "{}_{}".format(prefix, feature.upper())
        raw = os.environ.get(name, "").strip()
        if not raw:
            caps[feature] = default
            continue
        try:
            value = int(raw)
        except ValueError:
            raise RuntimeError("{} is not a whole number: {!r}".format(name, raw))
        if value < 0:
            raise RuntimeError("{} must be 0 or more: {!r}".format(name, raw))
        caps[feature] = value
    return caps


def beta_caps_from_env() -> Dict[str, int]:
    """feature -> daily request cap for the shared beta token. Read once at
    startup; a malformed value stops the service rather than running
    unbounded."""
    return _caps_from_env(BETA_CAP_ENV_PREFIX, _DEFAULT_BETA_CAPS)


def tooling_caps_from_env() -> Dict[str, int]:
    """Like beta_caps_from_env, for the internal tooling token (api #160)."""
    return _caps_from_env(TOOLING_CAP_ENV_PREFIX, _DEFAULT_TOOLING_CAPS)


def day_start(now: dt.datetime) -> dt.datetime:
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


async def spend_today(conn: AsyncConnection, now: dt.datetime) -> Dict[str, Decimal]:
    """feature -> cost_usd of today's (UTC) ok and pending rows, through the
    (feature, created_at) index. Features with no rows are left out."""
    rows = await conn.execute(
        select(ai_usage.c.feature, func.sum(ai_usage.c.cost_usd))
        .where(
            ai_usage.c.feature.in_(sorted(quotas.METERED_FEATURES)),
            ai_usage.c.status.in_(("ok", "pending")),
            ai_usage.c.created_at >= day_start(now),
        )
        .group_by(ai_usage.c.feature)
    )
    return {feature: spent for feature, spent in rows}


async def _device_usage_today(conn: AsyncConnection, device_key_id: str, feature: str, now: dt.datetime) -> int:
    """Units `device_key_id` has used today (UTC) against `feature`: `ok`
    rows and `pending` rows younger than PENDING_COUNTS_FOR, the same rule a
    user cap uses (quotas.usage)."""
    counted = and_(
        ai_usage.c.device_key_id == device_key_id,
        ai_usage.c.feature == feature,
        or_(
            ai_usage.c.status == "ok",
            and_(ai_usage.c.status == "pending", ai_usage.c.created_at > now - quotas.PENDING_COUNTS_FOR),
        ),
        ai_usage.c.created_at >= day_start(now),
    )
    used = (await conn.execute(select(func.coalesce(func.sum(ai_usage.c.units), 0)).where(counted))).scalar_one()
    return int(used)


async def beta_usage_today(conn: AsyncConnection, feature: str, now: dt.datetime) -> int:
    """Units the shared beta token has used today (UTC) against `feature`."""
    return await _device_usage_today(conn, BETA_DEVICE_KEY, feature, now)


async def tooling_usage_today(conn: AsyncConnection, feature: str, now: dt.datetime) -> int:
    """Units the tooling token has used today (UTC) against `feature`."""
    return await _device_usage_today(conn, TOOLING_DEVICE_KEY, feature, now)


async def _device_quota(
    conn: AsyncConnection,
    device_key_id: str,
    plan: str,
    feature: str,
    units: int,
    caps: Dict[str, int],
    now: dt.datetime,
) -> Optional[Dict[str, Any]]:
    """The 429 body when `device_key_id` has reached its daily cap on
    `feature`, else None."""
    cap = caps[feature]
    used = await _device_usage_today(conn, device_key_id, feature, now)
    if used + units <= cap:
        return None
    return {
        "reason": "quota",
        "feature": feature,
        "plan": plan,
        "limit": cap,
        "resets_at": (day_start(now) + dt.timedelta(days=1)).isoformat(),
    }


async def beta_quota(
    conn: AsyncConnection, feature: str, units: int, caps: Dict[str, int], now: dt.datetime
) -> Optional[Dict[str, Any]]:
    """The 429 body when the shared beta token has reached its daily cap on
    `feature`, else None."""
    return await _device_quota(conn, BETA_DEVICE_KEY, "beta", feature, units, caps, now)


async def tooling_quota(
    conn: AsyncConnection, feature: str, units: int, caps: Dict[str, int], now: dt.datetime
) -> Optional[Dict[str, Any]]:
    """Like beta_quota, for the internal tooling token (api #160)."""
    return await _device_quota(conn, TOOLING_DEVICE_KEY, "tooling", feature, units, caps, now)


async def paused(
    conn: AsyncConnection, feature: str, budgets: Dict[str, Decimal], now: dt.datetime
) -> Optional[Dict[str, Any]]:
    """The 503 body when `feature` has reached its own budget or the global
    one, else None. No query when neither is set."""
    scopes = [scope for scope in (feature, TOTAL) if scope in budgets]
    if not scopes:
        return None
    spend = await spend_today(conn, now)
    for scope in scopes:
        spent = sum(spend.values(), Decimal(0)) if scope == TOTAL else spend.get(feature, Decimal(0))
        if spent < budgets[scope]:
            continue
        if (now.date(), scope) not in _tripped:
            _tripped.add((now.date(), scope))
            log.warning(
                "daily budget reached",
                extra={"scope": scope, "budget_usd": str(budgets[scope]), "spent_usd": str(spent)},
            )
        return {
            "reason": "service_paused",
            "feature": feature,
            "resets_at": (day_start(now) + dt.timedelta(days=1)).isoformat(),
            "detail": "this feature is paused for today, try again later",
        }
    return None


async def _main() -> int:
    now = dt.datetime.now(dt.timezone.utc)
    budgets = from_env()
    engine = db.create_engine(config.database_url())
    try:
        async with engine.connect() as conn:
            spend = await spend_today(conn, now)
    finally:
        await engine.dispose()
    print("{} (UTC) spend so far".format(now.date().isoformat()))
    print("{:<16}{:>12}{:>12}".format("feature", "spent_usd", "budget_usd"))
    for feature in sorted(quotas.METERED_FEATURES) + [TOTAL]:
        spent = sum(spend.values(), Decimal(0)) if feature == TOTAL else spend.get(feature, Decimal(0))
        budget = budgets.get(feature)
        print("{:<16}{:>12.4f}{:>12}".format(feature, spent, "-" if budget is None else str(budget)))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
