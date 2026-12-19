"""The purge and retention jobs (design 7.2). Both are safe to run any
number of times, in any order, on any number of hosts.

- Purge: every account marked by DELETE /me is deleted, each in its own
  transaction, so one that fails is logged (its id only) and left for the
  next pass while the others and the retention deletes go ahead (api
  #177). First what the account holds in shared collections goes
  (sharing_purge.purge_account: its pages and elements, owned collections
  passed on or deleted, its links revoked), then the users row; the
  foreign keys do the rest: its sessions go, and subscriptions and
  ai_usage keep their rows with user_id set to null (pseudonymized).
  Taste events are already gone: DELETE /me deletes them, and they
  cascade. The running service does a pass FIRST_PURGE_DELAY after start,
  then every PURGE_INTERVAL (main.py), well inside the 24 hours the app
  promises; signing in again purges that one account at once (auth.py).
- Retention: rows past the periods in _retention are deleted, owned or
  not.
  app_store_notifications never held an owner: payloads are stored
  without appAccountToken (appstore.py).
- Shared files (collaboration design 6.4, api #175), after the purge and
  retention, in their own transactions: files unreferenced for 7 days and
  registrations still pending after 24 hours have their R2 keys queued in
  shared_asset_deletions and their rows deleted. Then the queue (with the
  keys page and collection deletes put there) goes to R2 by DeleteObjects,
  1,000 keys at a time (one DeleteObject per key when R2 refuses that
  call), and a key leaves the queue only once R2 confirms it. Without
  storage, or when R2 fails, the queue waits for the next pass; nothing
  else fails.
- The sync feed (api #176), in its own transaction: shared_changes rows
  older than 30 days, except the last change of each page that still
  exists, and shared_presence rows whose `until` has passed.
- Reports (api #178), last: those whose post to the moderation webhook
  failed are posted again (sharing_webhook.post_unposted). Reports
  themselves are kept a year from when they were made, open or closed
  (the retention step).

The hourly pass (run_forever) runs these as five steps -- the purge, the
retention deletes, the file sweep, the feed prune, the report posts -- and
a failure of one is logged and does not stop the others. purge.py as a
CLI runs all five.

    .venv/bin/python purge.py      one run now, prints the counts
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import sys
import uuid
from typing import Any, Dict, List, Optional

from sqlalchemy import Interval, delete, func, literal, literal_column, select, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

import config
import db
import sharing_purge
import sharing_webhook
import storage
from models import AiUsage, AppAttestKey, AppStoreNotification, Session, Subscription, TasteEvent, User
from sharing_models import SharedAssetDeletion, SharedReport

log = logging.getLogger("accounts.purge")

# The first pass waits only for startup to settle, not a whole interval.
FIRST_PURGE_DELAY = dt.timedelta(seconds=60)
PURGE_INTERVAL = dt.timedelta(hours=1)

users = User.__table__
deletions = SharedAssetDeletion.__table__

# Shared files (design 6.4): how long an unused file is kept.
UNREFERENCED_KEEP = dt.timedelta(days=7)  # a save may name it again (design 2.2)
PENDING_KEEP = dt.timedelta(hours=24)  # registered, never saved in a page


def _older_than(column: Any, now: dt.datetime, interval: str) -> Any:
    # Postgres month arithmetic, so "13 months" means calendar months.
    return column < literal(now) - literal_column("interval '{}'".format(interval), Interval)


def _retention(now: dt.datetime) -> Dict[str, Any]:
    """What each table keeps (README, Data retention)."""
    sessions = Session.__table__
    subscriptions = Subscription.__table__
    notifications = AppStoreNotification.__table__
    ai_usage = AiUsage.__table__
    attest = AppAttestKey.__table__
    taste_events = TasteEvent.__table__
    reports = SharedReport.__table__
    # Postgres's greatest() skips a null grace period.
    chain_end = func.greatest(subscriptions.c.expires_at, subscriptions.c.grace_period_expires_at)
    return {
        # An expired refresh token is refused before any other check.
        "sessions": delete(sessions).where(sessions.c.expires_at < now),
        # Refunds, disputes and tax questions about a chain.
        "subscriptions": delete(subscriptions).where(_older_than(chain_end, now, "13 months")),
        "app_store_notifications": delete(notifications).where(
            _older_than(notifications.c.processed_at, now, "1 year")
        ),
        # Cost reports; no quota window is longer than a month.
        "ai_usage": delete(ai_usage).where(_older_than(ai_usage.c.created_at, now, "13 months")),
        "app_attest_keys": delete(attest).where(_older_than(attest.c.last_used_at, now, "90 days")),
        "taste_events": delete(taste_events).where(_older_than(taste_events.c.occurred_at, now, "18 months")),
        # Safety review and legal holds (collaboration design 9.4): a year
        # from the report, open or closed (api #178).
        "shared_reports": delete(reports).where(_older_than(reports.c.created_at, now, "1 year")),
    }


async def purge_account(conn: AsyncConnection, user_id: uuid.UUID) -> Optional[Dict[str, int]]:
    """Deletes one account marked for deletion, in the caller's transaction:
    what it holds in shared collections first (design 9.1), then its users
    row. Returns the shared counts, or None when the row is gone or not
    marked (another pass, or a sign-in, got there first)."""
    marked = (
        await conn.execute(
            select(users.c.id).where(users.c.id == user_id, users.c.deletion_requested_at.is_not(None))
        )
    ).scalar_one_or_none()
    if marked is None:
        return None
    # Collections are locked before the users row (the routes' order).
    shared = await sharing_purge.purge_account(conn, user_id)
    gone = (
        await conn.execute(
            delete(users)
            .where(users.c.id == user_id, users.c.deletion_requested_at.is_not(None))
            .returning(users.c.id)
        )
    ).scalar_one_or_none()
    if gone is None:
        return None
    log.info("account purged", extra=dict({k: v for k, v in shared.items() if v}, user_id=str(user_id)))
    return shared


async def purge_deleted_accounts(conn: AsyncConnection, *where: Any) -> List[uuid.UUID]:
    """Delete the accounts marked for deletion (narrowed by `where`), in the
    caller's transaction; returns their ids. Sign-in uses it for one
    account; the hourly pass gives each account its own transaction
    (purge_accounts)."""
    marked = (
        await conn.execute(
            select(users.c.id).where(users.c.deletion_requested_at.is_not(None), *where).order_by(users.c.id)
        )
    ).scalars().all()
    return [user_id for user_id in marked if await purge_account(conn, user_id) is not None]


async def purge_accounts(engine: AsyncEngine) -> Dict[str, int]:
    """The purge step: each marked account in its own transaction. Returns
    the accounts purged (users), those that could not be (users_failed),
    and what they held in shared collections (sharing_purge.COUNTS)."""
    counts = {"users": 0, "users_failed": 0}
    shared = sharing_purge.new_counts()
    async with engine.connect() as conn:
        marked = (
            await conn.execute(
                select(users.c.id).where(users.c.deletion_requested_at.is_not(None)).order_by(users.c.id)
            )
        ).scalars().all()
    for user_id in marked:
        try:
            async with engine.begin() as conn:
                done = await purge_account(conn, user_id)
        except Exception as exc:  # noqa: BLE001 -- the next pass retries this one; the others go on
            log.warning("account purge failed", extra={"user_id": str(user_id), "error": type(exc).__name__})
            counts["users_failed"] += 1
            continue
        if done is not None:
            counts["users"] += 1
            for name, value in done.items():
                shared[name] += value
    counts.update(shared)
    return counts


async def delete_expired(engine: AsyncEngine, now: dt.datetime) -> Dict[str, int]:
    """The retention step: rows past their period, in one transaction;
    rows per table."""
    async with engine.begin() as conn:
        return {table: (await conn.execute(stmt)).rowcount for table, stmt in _retention(now).items()}


async def run_once(engine: AsyncEngine, now: dt.datetime) -> Dict[str, int]:
    """The purge, then the retention deletes (purge.py as a CLI, the tests;
    run_forever runs the two as separate steps). Returns rows per table,
    users_failed and sharing_purge.COUNTS."""
    accounts = await purge_accounts(engine)
    counts = {"users": accounts["users"], "users_failed": accounts["users_failed"]}
    counts.update(await delete_expired(engine, now))
    counts.update((name, accounts[name]) for name in sharing_purge.COUNTS)
    log.info("purge run", extra=counts)
    return counts


_QUEUE = (
    "WITH gone AS (DELETE FROM shared_assets WHERE {} RETURNING collection_id, id) "
    "INSERT INTO shared_asset_deletions (r2_key) "
    "SELECT 'c/' || collection_id::text || '/' || id::text FROM gone ON CONFLICT (r2_key) DO NOTHING"
)


async def queue_shared_files(conn: AsyncConnection, now: dt.datetime) -> Dict[str, int]:
    """Queues the R2 keys of files unreferenced for UNREFERENCED_KEEP and
    of registrations pending for PENDING_KEEP, and deletes their rows. A
    save that names such a file meanwhile holds its row (FOR UPDATE), and
    this DELETE then sees it referenced or ready and leaves it."""
    unreferenced = (
        await conn.execute(text(_QUEUE.format("unreferenced_since < :t")), {"t": now - UNREFERENCED_KEEP})
    ).rowcount
    pending = (
        await conn.execute(text(_QUEUE.format("state = 'pending' AND created_at < :t")), {"t": now - PENDING_KEEP})
    ).rowcount
    return {"shared_files_unreferenced": unreferenced, "shared_files_pending": pending}


async def delete_queued_files(engine: AsyncEngine, store: Optional[storage.Storage]) -> Dict[str, int]:
    """Sends the queue to R2, storage.DELETE_BATCH keys per DeleteObjects,
    each key once per pass (in key order). A key leaves the queue only
    when R2 confirms it. The batch's rows stay locked until then, so a new
    registration of one of those files (which unqueues its key) waits, and
    its upload cannot be deleted. Other hosts skip locked rows."""
    counts = {"r2_deleted": 0, "r2_refused": 0, "r2_failed_batches": 0, "r2_one_by_one_batches": 0}
    if store is None:
        return counts
    after = ""
    while True:
        async with engine.begin() as conn:
            keys = list(
                (
                    await conn.execute(
                        select(deletions.c.r2_key)
                        .where(deletions.c.r2_key > after)
                        .order_by(deletions.c.r2_key)
                        .limit(storage.DELETE_BATCH)
                        .with_for_update(skip_locked=True)
                    )
                ).scalars()
            )
            if not keys:
                break
            after = keys[-1]
            stopped = None
            try:
                deleted, refused = await store.delete(keys)
            except storage.BatchRefused as exc:
                # R2 refused the call itself (maybe the CRC32 header botocore
                # sends): DeleteObject per key, which carries no body.
                log.warning("shared file batch delete refused; deleting one by one", extra={"error": exc.code})
                counts["r2_one_by_one_batches"] += 1
                deleted, refused, stopped = await store.delete_each(keys)
            except storage.StorageError as exc:
                # The batch stays queued; the next pass tries again.
                log.warning("shared file deletes failed", extra={"error": str(exc), "keys": len(keys)})
                counts["r2_failed_batches"] += 1
                break
            confirmed = set(deleted) & set(keys)
            if confirmed:
                await conn.execute(deletions.delete().where(deletions.c.r2_key.in_(confirmed)))
            counts["r2_deleted"] += len(confirmed)
            counts["r2_refused"] += len(set(refused) & set(keys))
            if stopped is not None:
                log.warning("shared file deletes failed", extra={"error": stopped})
                counts["r2_failed_batches"] += 1
                break
        if len(keys) < storage.DELETE_BATCH:
            break
    return counts


async def sweep_shared_files(
    engine: AsyncEngine, store: Optional[storage.Storage], now: dt.datetime
) -> Dict[str, int]:
    """The shared-file step of the hourly pass (design 6.4)."""
    async with engine.begin() as conn:
        counts = await queue_shared_files(conn, now)
    counts.update(await delete_queued_files(engine, store))
    async with engine.connect() as conn:
        counts["r2_queued"] = (await conn.execute(select(func.count()).select_from(deletions))).scalar_one()
    if store is None and counts["r2_queued"]:
        log.warning("shared file deletes wait: storage not configured", extra={"queued": counts["r2_queued"]})
    log.info("shared file sweep", extra=counts)
    return counts


FEED_KEEP = dt.timedelta(days=30)  # shared_changes (collaboration design 5.1)

# Changes older than FEED_KEEP, except the last change of each page that
# still exists: sync takes a page's `seq` from it, and a resync's pages
# are the live pages whose last change is after the cursor (api #176).
_PRUNE_FEED = (
    "WITH latest AS ("
    " SELECT l.collection_id, max(l.seq) AS seq FROM shared_changes l"
    " JOIN shared_pages p ON p.id = l.ref_id AND p.collection_id = l.collection_id"
    " WHERE l.kind = 'page' GROUP BY l.collection_id, l.ref_id) "
    "DELETE FROM shared_changes c WHERE c.at < :t "
    "AND NOT EXISTS (SELECT 1 FROM latest k WHERE k.collection_id = c.collection_id AND k.seq = c.seq)"
)


async def prune_shared_feed(engine: AsyncEngine, now: dt.datetime) -> Dict[str, int]:
    """The sync step of the hourly pass (api #176), in its own transaction:
    feed rows older than FEED_KEEP (each live page keeps its last change)
    and presence rows whose `until` has passed. A cursor older than a
    pruned change gets a resync (sharing_sync.py)."""
    async with engine.begin() as conn:
        counts = {
            "shared_changes": (await conn.execute(text(_PRUNE_FEED), {"t": now - FEED_KEEP})).rowcount,
            "shared_presence": (
                await conn.execute(text("DELETE FROM shared_presence WHERE until < :now"), {"now": now})
            ).rowcount,
        }
    log.info("shared feed pruned", extra=counts)
    return counts


async def run_forever(
    engine: AsyncEngine,
    store: Optional[storage.Storage] = None,
    webhook: Optional[sharing_webhook.ReportWebhook] = None,
) -> None:
    """main.py runs this for the service's lifetime: FIRST_PURGE_DELAY
    after start, then every PURGE_INTERVAL. Each pass runs five steps, each
    on its own: the purge (one transaction per account), the retention
    deletes, the shared-file sweep, the feed prune, then the report posts
    that failed (api #178). A failure of one is logged, does not stop the
    others, and is retried at the next pass."""
    delay = FIRST_PURGE_DELAY
    while True:
        await asyncio.sleep(delay.total_seconds())
        delay = PURGE_INTERVAL
        now = dt.datetime.now(dt.timezone.utc)
        try:
            log.info("purge run", extra=await purge_accounts(engine))
        except Exception as exc:  # noqa: BLE001 -- the next run retries
            log.warning("purge run failed", extra={"error": type(exc).__name__})
        try:
            log.info("retention run", extra=await delete_expired(engine, now))
        except Exception as exc:  # noqa: BLE001 -- the next run retries
            log.warning("retention run failed", extra={"error": type(exc).__name__})
        try:
            await sweep_shared_files(engine, store, now)
        except Exception as exc:  # noqa: BLE001 -- the next run retries
            log.warning("shared file sweep failed", extra={"error": type(exc).__name__})
        try:
            await prune_shared_feed(engine, now)
        except Exception as exc:  # noqa: BLE001 -- the next run retries
            log.warning("shared feed prune failed", extra={"error": type(exc).__name__})
        try:
            await sharing_webhook.post_unposted(engine, webhook)
        except Exception as exc:  # noqa: BLE001 -- the next run retries
            log.warning("shared report posts failed", extra={"error": type(exc).__name__})


async def _main() -> int:
    engine = db.create_engine(config.database_url())
    webhook = sharing_webhook.from_config()
    try:
        now = dt.datetime.now(dt.timezone.utc)
        counts = await run_once(engine, now)
        swept = await sweep_shared_files(engine, storage.from_config(), now)
        pruned = await prune_shared_feed(engine, now)
        posted = await sharing_webhook.post_unposted(engine, webhook)
    finally:
        await engine.dispose()
        if webhook is not None:
            await webhook.aclose()
    for table, count in counts.items():
        if table == "users_failed" or table in sharing_purge.COUNTS:
            print("{}: {}".format(table, count))
        else:
            print("{}: {} row(s) deleted".format(table, count))
    for step, count in swept.items():
        print("{}: {}".format(step, count))
    for table, count in pruned.items():
        print("{}: {} row(s) pruned".format(table, count))
    for step, count in posted.items():
        print("{}: {}".format(step, count))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
