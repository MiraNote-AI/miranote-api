"""Moderation commands for shared collections (collaboration v0, api
#178; collaboration design 11). There is no admin UI in the beta: a team
member runs these on the server, as purge.py and backfill.py are run, to
read a report from the moderation channel and act on it.

    .venv/bin/python -m sharing_admin show-report <report_id>
    .venv/bin/python -m sharing_admin show-link <link_id>
    .venv/bin/python -m sharing_admin remove-page <page_id>
    .venv/bin/python -m sharing_admin remove-user-content <user_id> [--collection <collection_id>]
    .venv/bin/python -m sharing_admin suspend-user <user_id>
    .venv/bin/python -m sharing_admin unsuspend-user <user_id>
    .venv/bin/python -m sharing_admin close-report <report_id> actioned|dismissed

- show-report prints the report (with its note), the collection, the
  reported user and page, the page's elements, and a 15-minute presigned
  GET URL for each of the page's files. It downloads nothing and changes
  nothing. Without the R2 settings the files are listed without URLs.
- show-link prints an invite link, its collection and the collection's
  pages: a report emailed from the share page (share_site.py, api #179)
  carries only the link id.
- remove-page deletes a page as its owner would (route 15): its files are
  queued for deletion in R2 and the members' phones drop it at their next
  sync.
- remove-user-content takes the user's pages, elements and files out of
  one collection, or of every collection (sharing_purge.purge_user, as
  leave and remove do). Their memberships stay; remove or suspend them too
  if needed.
- suspend-user sets shared_profiles.suspended_at: every sharing write and
  join of theirs answers 403 suspended (sharing.writer). They can still
  read, sync, report, block and leave. unsuspend-user clears it.
- close-report marks a report actioned or dismissed, with the time.

Each command runs in one transaction and prints what it found or
changed. User text (notes, names, titles, page text) is printed quoted,
with control and format characters escaped, so it cannot move the
terminal. Nothing secret is printed: the presigned URLs are the only
credentials, and they expire after 15 minutes. Exit 0 when done, 1 when
the id is not found, 2 for a usage error, 3 when the command failed (only
the error's type is printed: a database error can quote row values).

Needs DATABASE_URL, and the R2_* settings for show-report's URLs
(config.py).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import sys
import unicodedata
import uuid
from typing import Any, List, Optional, TextIO

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

import config
import db
import sharing
import sharing_pages
import sharing_purge
import storage
from sharing_models import SharedReport

URL_TTL = dt.timedelta(minutes=15)

reports = SharedReport.__table__
users = sharing.users
profiles = sharing.profiles
collections = sharing.collections
pages = sharing.pages
assets = sharing.assets
links = sharing.links
members = sharing.members

NOT_FOUND = 1


def _shown(value: Optional[str]) -> str:
    """User text, quoted, with control, format and unassigned characters
    (escape sequences, bidi overrides) written as \\uXXXX."""
    if value is None:
        return "none"
    out = []
    for ch in value:
        if ch in ('"', "\\"):
            out.append("\\" + ch)
        elif unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Co", "Cn"):
            out.append("\\u{:04x}".format(ord(ch)) if ord(ch) <= 0xFFFF else "\\U{:08x}".format(ord(ch)))
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _when(value: Optional[dt.datetime]) -> str:
    return value.isoformat() if value is not None else "-"


# --- show-report ------------------------------------------------------------------


def _elements(doc: Any) -> List[str]:
    """One line per element of a page doc: kind, author, and its text or
    file name."""
    memory = doc.get("memory") if isinstance(doc, dict) else None
    items = memory.get("items") if isinstance(memory, dict) else None
    authors = doc.get("authors") if isinstance(doc, dict) and isinstance(doc.get("authors"), dict) else {}
    authors = {str(k).lower(): v for k, v in authors.items()}
    lines = []
    for number, item in enumerate(items if isinstance(items, list) else [], 1):
        content = item.get("content") if isinstance(item, dict) else None
        kind = content.get("kind") if isinstance(content, dict) else None
        payload = content.get(kind) if isinstance(content, dict) and isinstance(kind, str) else None
        author = authors.get(str(item.get("id")).lower()) if isinstance(item, dict) else None
        if kind == "text" and isinstance(payload, dict):
            what = _shown(payload.get("text") if isinstance(payload.get("text"), str) else None)
        elif isinstance(payload, dict):
            what = "file " + _shown(payload.get("fileName") if isinstance(payload.get("fileName"), str) else None)
        else:
            what = ""
        lines.append("  element {}: {} by {} {}".format(number, _shown(kind if isinstance(kind, str) else None),
                                                       author or "?", what).rstrip())
    background = memory.get("backgroundFileName") if isinstance(memory, dict) else None
    if isinstance(background, str) and background:
        lines.append("  backdrop: file " + _shown(background))
    return lines


async def show_report(conn: AsyncConnection, store: Optional[storage.Storage], report_id: uuid.UUID,
                      out: TextIO) -> int:
    report = (await conn.execute(select(reports).where(reports.c.id == report_id))).one_or_none()
    if report is None:
        print("no report {}".format(report_id), file=sys.stderr)
        return NOT_FOUND
    print("report {}".format(report.id), file=out)
    print("  status: {} (handled {})".format(report.status, _when(report.handled_at)), file=out)
    print("  reason: {}".format(report.reason), file=out)
    print("  made: {}".format(_when(report.created_at)), file=out)
    print("  posted to the moderation channel: {}".format(_when(report.posted_at) if report.posted_at else "not yet"),
          file=out)
    print("  reporter: {}".format(report.reporter_id or "none (account deleted)"), file=out)
    print("  note: {}".format(_shown(report.note)), file=out)

    collection = (
        await conn.execute(select(collections).where(collections.c.id == report.collection_id))
    ).one_or_none()
    if collection is None:
        print("collection {}: gone".format(report.collection_id), file=out)
    else:
        print("collection {}: {}, owner {}".format(collection.id, _shown(collection.title), collection.owner_id),
              file=out)

    if report.reported_user_id is None:
        print("reported user: none", file=out)
    else:
        profile = (
            await conn.execute(
                select(profiles.c.display_name, profiles.c.suspended_at).where(
                    profiles.c.user_id == report.reported_user_id
                )
            )
        ).one_or_none()
        role = await sharing._role(conn, report.collection_id, report.reported_user_id)
        print(
            "reported user {}: name {}, role {}, {}".format(
                report.reported_user_id,
                _shown(profile.display_name if profile else None),
                role or "none",
                "suspended since " + _when(profile.suspended_at) if profile and profile.suspended_at else "not suspended",
            ),
            file=out,
        )
        theirs = (
            await conn.execute(
                select(pages.c.id, pages.c.title)
                .where(pages.c.collection_id == report.collection_id, pages.c.author_id == report.reported_user_id)
                .order_by(pages.c.created_at, pages.c.id)
            )
        ).all()
        print("  their pages in this collection: {}".format(len(theirs)), file=out)
        for row in theirs:
            print("    page {}: {}".format(row.id, _shown(row.title)), file=out)

    if report.page_id is None:
        print("page: none", file=out)
        return 0
    page = (
        await conn.execute(
            select(pages).where(pages.c.id == report.page_id, pages.c.collection_id == report.collection_id)
        )
    ).one_or_none()
    if page is None:
        print("page {}: gone".format(report.page_id), file=out)
        return 0
    print(
        "page {}: {}, {}, author {}, version {}, updated {}".format(
            page.id, _shown(page.title), page.mode, page.author_id, page.version, _when(page.updated_at)
        ),
        file=out,
    )
    for line in _elements(page.doc):
        print(line, file=out)
    files = (
        await conn.execute(
            select(assets.c.id, assets.c.kind, assets.c.content_type, assets.c.byte_size, assets.c.state,
                   assets.c.uploader_id)
            .where(assets.c.collection_id == page.collection_id, assets.c.page_id == page.id)
            .order_by(assets.c.created_at, assets.c.id)
        )
    ).all()
    if store is None:
        print("files of the page: {} (no URLs: R2 is not configured)".format(len(files)), file=out)
    else:
        until = dt.datetime.now(dt.timezone.utc) + URL_TTL
        print("files of the page: {} (GET URLs valid 15 minutes, until {})".format(len(files), _when(until)),
              file=out)
    for row in files:
        print("  file {}: {} {} {} bytes, {}, by {}".format(
            row.id, row.kind, row.content_type, row.byte_size, row.state, row.uploader_id), file=out)
        if store is not None and row.state == "ready":
            print("    " + store.presign_get(storage.object_key(page.collection_id, row.id), ttl=URL_TTL), file=out)
    return 0


async def show_link(conn: AsyncConnection, link_id: uuid.UUID, out: TextIO) -> int:
    link = (await conn.execute(select(links).where(links.c.id == link_id))).one_or_none()
    if link is None:
        print("no link {}".format(link_id), file=sys.stderr)
        return NOT_FOUND
    if link.revoked_at is not None:
        state = "revoked " + _when(link.revoked_at)
    elif link.expires_at <= dt.datetime.now(dt.timezone.utc):
        state = "expired"
    else:
        state = "live"
    print("link {}: {}, made {} by {}, expires {}, {}, {} join(s)".format(
        link.id, link.role, _when(link.created_at), link.created_by or "none", _when(link.expires_at), state,
        link.join_count), file=out)
    collection = (
        await conn.execute(select(collections).where(collections.c.id == link.collection_id))
    ).one()
    active = (
        await conn.execute(
            select(func.count()).select_from(members).where(
                members.c.collection_id == collection.id, members.c.role.in_(sharing.ACTIVE_ROLES)
            )
        )
    ).scalar_one()
    print("collection {}: {}, owner {}, {} member(s), cover {}".format(
        collection.id, _shown(collection.title), collection.owner_id, active,
        collection.cover_page_id or "none (the newest snapshot)"), file=out)
    rows = (
        await conn.execute(
            select(pages.c.id, pages.c.title, pages.c.mode, pages.c.author_id)
            .where(pages.c.collection_id == collection.id)
            .order_by(pages.c.created_at, pages.c.id)
        )
    ).all()
    print("  pages: {}".format(len(rows)), file=out)
    for row in rows:
        print("    page {}: {}, {}, author {}".format(row.id, _shown(row.title), row.mode, row.author_id), file=out)
    return 0


# --- the commands that change something -----------------------------------------------


async def remove_page(conn: AsyncConnection, page_id: uuid.UUID, out: TextIO) -> int:
    collection_id = (
        await conn.execute(select(pages.c.collection_id).where(pages.c.id == page_id))
    ).scalar_one_or_none()
    if collection_id is not None:
        await sharing._lock_collection(conn, collection_id)
        # Again under the lock: a delete may have come first.
        collection_id = (
            await conn.execute(select(pages.c.collection_id).where(pages.c.id == page_id))
        ).scalar_one_or_none()
    if collection_id is None:
        print("no page {}".format(page_id), file=sys.stderr)
        return NOT_FOUND
    queued, seq = await sharing_pages.remove_page(conn, collection_id, page_id)
    print("page {} removed from collection {}: {} file(s) queued for deletion, change {}".format(
        page_id, collection_id, queued, seq), file=out)
    return 0


async def remove_user_content(conn: AsyncConnection, user_id: uuid.UUID, collection_id: Optional[uuid.UUID],
                              out: TextIO) -> int:
    if (await conn.execute(select(users.c.id).where(users.c.id == user_id))).scalar_one_or_none() is None:
        print("no account {}".format(user_id), file=sys.stderr)
        return NOT_FOUND
    if collection_id is not None and (
        await conn.execute(select(collections.c.id).where(collections.c.id == collection_id))
    ).scalar_one_or_none() is None:
        print("no collection {}".format(collection_id), file=sys.stderr)
        return NOT_FOUND
    counts = await sharing_purge.purge_user(conn, user_id, collection_id)
    where = "collection {}".format(collection_id) if collection_id else "every collection"
    print("user {}: content removed from {}".format(user_id, where), file=out)
    for name in sharing_purge.COUNTS:
        print("  {}: {}".format(name, counts[name]), file=out)
    print("  memberships unchanged", file=out)
    return 0


async def suspend_user(conn: AsyncConnection, user_id: uuid.UUID, out: TextIO) -> int:
    if (await conn.execute(select(users.c.id).where(users.c.id == user_id))).scalar_one_or_none() is None:
        print("no account {}".format(user_id), file=sys.stderr)
        return NOT_FOUND
    before = (
        await conn.execute(select(profiles.c.suspended_at).where(profiles.c.user_id == user_id).with_for_update())
    ).one_or_none()
    if before is not None and before.suspended_at is not None:
        print("user {} was already suspended since {}; unchanged".format(user_id, _when(before.suspended_at)),
              file=out)
        return 0
    # A user who never chose a name gets a row that only holds this
    # (migration 0007); unsuspend-user deletes it again.
    at = (
        await conn.execute(
            pg_insert(profiles)
            .values(user_id=user_id, display_name=None, suspended_at=func.now())
            .on_conflict_do_update(index_elements=[profiles.c.user_id], set_={"suspended_at": func.now()})
            .returning(profiles.c.suspended_at)
        )
    ).scalar_one()
    print("user {} suspended at {}: sharing writes and joins now answer 403 suspended".format(user_id, _when(at)),
          file=out)
    return 0


async def unsuspend_user(conn: AsyncConnection, user_id: uuid.UUID, out: TextIO) -> int:
    row = (
        await conn.execute(
            select(profiles.c.display_name, profiles.c.suspended_at)
            .where(profiles.c.user_id == user_id)
            .with_for_update()
        )
    ).one_or_none()
    if row is None or row.suspended_at is None:
        print("user {} was not suspended; unchanged".format(user_id), file=out)
        return 0
    where = profiles.c.user_id == user_id
    if row.display_name is None:
        # The row only held the suspension (suspend-user made it).
        await conn.execute(delete(profiles).where(where))
    else:
        await conn.execute(update(profiles).where(where).values(suspended_at=None))
    print("user {} no longer suspended (was since {})".format(user_id, _when(row.suspended_at)), file=out)
    return 0


async def close_report(conn: AsyncConnection, report_id: uuid.UUID, status: str, out: TextIO) -> int:
    before = (
        await conn.execute(select(reports.c.status).where(reports.c.id == report_id).with_for_update())
    ).scalar_one_or_none()
    if before is None:
        print("no report {}".format(report_id), file=sys.stderr)
        return NOT_FOUND
    at = (
        await conn.execute(
            update(reports)
            .where(reports.c.id == report_id)
            .values(status=status, handled_at=func.now())
            .returning(reports.c.handled_at)
        )
    ).scalar_one()
    print("report {}: {} -> {} at {}".format(report_id, before, status, _when(at)), file=out)
    return 0


# --- the CLI ------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="python -m sharing_admin", description=__doc__.splitlines()[0])
    sub = top.add_subparsers(dest="command", required=True)
    one = sub.add_parser("show-report", help="print a report, its page and 15-minute URLs of the page's files")
    one.add_argument("report_id", type=uuid.UUID)
    one = sub.add_parser("show-link", help="print an invite link, its collection and its pages")
    one.add_argument("link_id", type=uuid.UUID)
    one = sub.add_parser("remove-page", help="delete a page and queue its files")
    one.add_argument("page_id", type=uuid.UUID)
    one = sub.add_parser("remove-user-content", help="take a user's pages, elements and files out")
    one.add_argument("user_id", type=uuid.UUID)
    one.add_argument("--collection", type=uuid.UUID, default=None, help="only this collection (default: every one)")
    one = sub.add_parser("suspend-user", help="refuse the user's sharing writes and joins (403 suspended)")
    one.add_argument("user_id", type=uuid.UUID)
    one = sub.add_parser("unsuspend-user", help="lift a suspension")
    one.add_argument("user_id", type=uuid.UUID)
    one = sub.add_parser("close-report", help="mark a report actioned or dismissed")
    one.add_argument("report_id", type=uuid.UUID)
    one.add_argument("status", choices=("actioned", "dismissed"))
    return top


async def run(argv: List[str], engine: AsyncEngine, store: Optional[storage.Storage], out: TextIO) -> int:
    """Runs one command in one transaction; a refusal (not found) rolls
    it back too. Raises SystemExit(2) for a usage error (argparse)."""
    args = parser().parse_args(argv)

    async def command(conn: AsyncConnection) -> int:
        if args.command == "show-report":
            return await show_report(conn, store, args.report_id, out)
        if args.command == "show-link":
            return await show_link(conn, args.link_id, out)
        if args.command == "remove-page":
            return await remove_page(conn, args.page_id, out)
        if args.command == "remove-user-content":
            return await remove_user_content(conn, args.user_id, args.collection, out)
        if args.command == "suspend-user":
            return await suspend_user(conn, args.user_id, out)
        if args.command == "unsuspend-user":
            return await unsuspend_user(conn, args.user_id, out)
        return await close_report(conn, args.report_id, args.status, out)

    async with engine.connect() as conn:
        async with conn.begin() as transaction:
            code = await command(conn)
            if code != 0:
                await transaction.rollback()
    return code


async def _main(argv: List[str]) -> int:
    engine = db.create_engine(config.database_url())
    try:
        needs_storage = bool(argv) and argv[0] == "show-report"
        return await run(argv, engine, storage.from_config() if needs_storage else None, sys.stdout)
    except Exception as exc:  # noqa: BLE001 -- the type only: a database error can quote row values
        print("failed: {} (nothing was changed)".format(type(exc).__name__), file=sys.stderr)
        return 3
    finally:
        await engine.dispose()


if __name__ == "__main__":
    sys.exit(asyncio.run(_main(sys.argv[1:])))
