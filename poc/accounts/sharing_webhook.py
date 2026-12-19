"""The moderation webhook of shared-collection reports (collaboration v0,
api #178): collaboration design 11 and decision Q15 -- reports reach a
private Discord channel, where the team answers them (Jason within 24 h
in the beta).

A report is stored first (route 19, sharing_safety.py) and posted after
its transaction commits. The post holds the report id, its reason, the
collection id, the page id and whether a note was written, and nothing
else: no note text, no name, no title, no image, no file URL. The
moderator reads the rest with `python -m sharing_admin show-report <id>`.

`shared_reports.posted_at` records the post. A post that fails (Discord
down, a timeout, a 429, any answer other than 2xx) leaves it null, and the
hourly pass (purge.py) posts the report again, oldest first, stopping at
the first failure. A report is never lost to a failed post: it is in the
database before anything is sent.

Each post holds the report's row lock (FOR UPDATE SKIP LOCKED), so the
route's post and the hourly pass, or two hosts, never post one report at
the same time; another that finds the row locked skips it. A post that
Discord took but whose posted_at did not commit is posted again (at least
once).

Without SHARING_REPORT_WEBHOOK_URL, from_config() returns None: reports
are stored and nothing is posted. The URL carries the webhook's token, so
it is never logged; a failure is logged by status code or exception type.

This module does not import sharing.py (which imports auth, which imports
purge), so purge.py can import it.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, Optional

import httpx
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

import config
from sharing_models import SharedReport

log = logging.getLogger("accounts.sharing")

reports = SharedReport.__table__

TIMEOUT = 5.0  # seconds; the route's post runs after its answer is sent
RETRY_BATCH = 100  # reports the hourly pass posts at most


class ReportWebhook:
    """Posts to one webhook URL, which it never shows."""

    def __init__(self, url: str, transport: Optional[httpx.AsyncBaseTransport] = None):
        self._url = url
        self.client = httpx.AsyncClient(timeout=TIMEOUT, transport=transport, follow_redirects=False)

    def __repr__(self) -> str:
        return "ReportWebhook(url hidden)"

    async def post(self, payload: Dict[str, Any]) -> Optional[str]:
        """None when the webhook took it (2xx), else why not: the status
        code, or the exception's type. Never the URL."""
        try:
            answer = await self.client.post(self._url, json=payload)
        except httpx.HTTPError as exc:
            return type(exc).__name__
        if 200 <= answer.status_code < 300:
            return None
        return "status {}".format(answer.status_code)

    async def aclose(self) -> None:
        await self.client.aclose()


def from_config(transport: Optional[httpx.AsyncBaseTransport] = None) -> Optional[ReportWebhook]:
    url = config.report_webhook_url()
    if url is None:
        log.warning("report webhook not configured: SHARING_REPORT_WEBHOOK_URL unset; reports are only stored")
        return None
    return ReportWebhook(url, transport)


def message(report: Any) -> Dict[str, Any]:
    """The Discord post: ids, the reason and whether a note exists, as
    plain text. allowed_mentions is empty, so nothing in it pings anyone."""
    lines = [
        "New shared report {}".format(report.id),
        "reason: {}".format(report.reason),
        "collection: {}".format(report.collection_id),
        "page: {}".format(report.page_id if report.page_id is not None else "none"),
        "note: {}".format("yes" if report.note else "no"),
        "Read it with: `python -m sharing_admin show-report {}`".format(report.id),
    ]
    return {"content": "\n".join(lines), "allowed_mentions": {"parse": []}}


async def post_report(engine: AsyncEngine, webhook: Optional[ReportWebhook], report_id: uuid.UUID) -> Optional[bool]:
    """Posts one report that is not posted yet: True when the webhook took
    it, False when the post failed (posted_at stays null), None when there
    is nothing to do (no webhook, posted already, gone, or another post of
    it is running)."""
    if webhook is None:
        return None
    async with engine.begin() as conn:
        report = (
            await conn.execute(
                select(reports.c.id, reports.c.reason, reports.c.collection_id, reports.c.page_id, reports.c.note)
                .where(reports.c.id == report_id, reports.c.posted_at.is_(None))
                .with_for_update(skip_locked=True)
            )
        ).one_or_none()
        if report is None:
            return None
        error = await webhook.post(message(report))
        if error is not None:
            log.warning("shared report post failed", extra={"report_id": str(report_id), "error": error})
            return False
        await conn.execute(update(reports).where(reports.c.id == report_id).values(posted_at=func.now()))
    log.info("shared report posted", extra={"report_id": str(report_id)})
    return True


async def post_after_commit(engine: AsyncEngine, webhook: Optional[ReportWebhook], report_id: uuid.UUID) -> None:
    """Route 19's background task, run after its answer: post_report, with
    any error logged by type only (the report stays for the hourly pass)."""
    try:
        await post_report(engine, webhook, report_id)
    except Exception as exc:  # noqa: BLE001 -- the hourly pass retries; a traceback could quote row values
        log.warning("shared report post failed", extra={"report_id": str(report_id), "error": type(exc).__name__})


async def post_unposted(engine: AsyncEngine, webhook: Optional[ReportWebhook]) -> Dict[str, int]:
    """The hourly pass's step: posts reports whose post failed, oldest
    first, at most RETRY_BATCH, each in its own transaction, and stops at
    the first failure (the webhook is likely down; the rest wait for the
    next pass). Returns the reports posted and those still unposted."""
    posted, stopped = 0, False
    if webhook is not None:
        async with engine.connect() as conn:
            waiting = (
                await conn.execute(
                    select(reports.c.id)
                    .where(reports.c.posted_at.is_(None))
                    .order_by(reports.c.created_at, reports.c.id)
                    .limit(RETRY_BATCH)
                )
            ).scalars().all()
        for report_id in waiting:
            done = await post_report(engine, webhook, report_id)
            if done is False:
                stopped = True
                break
            posted += int(bool(done))
    async with engine.connect() as conn:
        unposted = (
            await conn.execute(select(func.count()).select_from(reports).where(reports.c.posted_at.is_(None)))
        ).scalar_one()
    counts = {"shared_reports_posted": posted, "shared_reports_unposted": unposted}
    if webhook is None:
        if unposted:
            log.warning("shared reports wait: report webhook not configured", extra={"unposted": unposted})
    else:
        log.info("shared reports posted", extra=dict(counts, stopped_at_a_failure=stopped))
    return counts
