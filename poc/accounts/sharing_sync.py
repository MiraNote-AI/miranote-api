"""The sync feed (collaboration v0, api #176): route 5 of the
collaboration design (MiraNote-AI/.github#40), sections 5.1, 2.3 and 6.2,
in the shapes the phone reads (ios #324 and #325, the comments on api #176).

    POST /shared/sync  {"cursors": {"<collection_id>": <seq>}}
        -> {"collections": [...], "removed": [{"id", "why"}],
            "blocked_user_ids": [...], "server_time"}

For each collection where the caller is owner, editor or viewer:

    {"id", "title", "owner_id", "cover_page_id", "role", "seq",
     "members": [{"user_id", "display_name", "role", "joined_at"}] | null,
     "pages": [page | {"id", "seq", "deleted": true}],
     "has_more", "resync", "page_ids": [...] | null,
     "editing": [{"page_id", "user_id", "until"}]}

- `seq` is the cursor to send next time. With `has_more` it is the `seq`
  of the last page in this answer, otherwise the collection's last change.
- `pages` are the pages written or deleted after the cursor, in `seq`
  order, at most PAGE_LIMIT. A page is route 14's answer, with the `seq` of
  the change that last wrote it; a deleted page is `{"id", "seq",
  "deleted": true}`. The docs of the whole answer stay within
  ANSWER_BYTES: past it, a collection answers `has_more` with the pages
  that fit (maybe none, and then `seq` is the cursor it was sent).
- `members` is the full list (owner, editor, viewer) when a `member`
  change is after the cursor, on a cursor of 0 (or none) and on a resync;
  otherwise null; `joined_at` is in server_time's form. A display-name
  change writes a `member` change in each
  of the user's collections (sharing.put_profile), so a rename comes
  through here.
- `resync` with `page_ids`: some change after the cursor was pruned
  (30 days, purge.prune_shared_feed), so the deletions since the cursor
  are lost. `page_ids` lists every page of the collection and the phone
  drops the others; `pages` still holds only the live pages written after
  the cursor, PAGE_LIMIT at a time, and the continuation advances.
- `editing` lists presence rows (route 16) whose `until` is in the
  future, of members still in the collection.

A collection the phone sends no cursor for (just joined) is answered from
cursor 0. A cursor the server has not reached (a collection deleted and
made again with the same id) is answered as a resync from 0.

`removed` answers each cursor of a collection the caller is no longer in:
`deleted` when the collection is gone (its feed went with it), `removed`
when the caller's row has the role `removed` (the owner removed them), and
`left` when the caller has no row (they left; the phone shows no notice).

`blocked_user_ids` are the users the caller has blocked (shared_blocks).
Their pages are still in `pages`: hiding them is the app's (design 11).

The whole answer is read in one REPEATABLE READ, READ ONLY transaction: one
snapshot, so a page and the `seq` that comes with it agree.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field, conint
from sqlalchemy import and_, exists, func, select, text
from sqlalchemy.ext.asyncio import AsyncConnection

import sharing
import sharing_pages
from auth import current_user
from sharing import ACTIVE_ROLES
from sharing_models import SharedPresence

router = APIRouter()

collections = sharing.collections
members = sharing.members
profiles = sharing.profiles
pages = sharing.pages
changes = sharing.changes
blocks = sharing.blocks
presence = SharedPresence.__table__

PAGE_LIMIT = 200  # pages per collection per answer (design 5.1)
# The docs of one answer, as compact UTF-8 JSON, across its collections: a
# doc may be 256 KB and a user is in up to 150 collections. Past it, the
# rest waits for the next call (has_more), and the first page always goes.
ANSWER_BYTES = 8_000_000
MAX_CURSORS = 500  # a user is in at most 150 collections (50 owned, 100 joined)
SEQ_MAX = 2**63 - 1  # shared_collections.seq is a bigint


class SyncBody(BaseModel):
    """Cursor keys are collection ids in either case; values are the `seq`
    of the last answer, 0 or more."""

    cursors: Dict[uuid.UUID, conint(strict=True, ge=0, le=SEQ_MAX)] = Field(  # type: ignore[valid-type]
        default_factory=dict, max_length=MAX_CURSORS
    )


def _time(value: dt.datetime) -> str:
    """ISO 8601 in UTC with milliseconds and Z, as the phone writes dates."""
    value = value.astimezone(dt.timezone.utc)
    return value.strftime("%Y-%m-%dT%H:%M:%S.") + "{:03d}Z".format(value.microsecond // 1000)


async def _kept_since(conn: AsyncConnection, collection_id: uuid.UUID, cursor: int, seq: int) -> bool:
    """True when every change after the cursor is still in the feed. The
    prune keeps each live page's last change, so the kept rows need not be
    contiguous: count them."""
    kept = (
        await conn.execute(
            select(func.count())
            .select_from(changes)
            .where(changes.c.collection_id == collection_id, changes.c.seq > cursor)
        )
    ).scalar_one()
    return kept == seq - cursor


async def _member_changed(conn: AsyncConnection, collection_id: uuid.UUID, cursor: int) -> bool:
    return bool(
        (
            await conn.execute(
                select(
                    exists().where(
                        changes.c.collection_id == collection_id,
                        changes.c.kind == "member",
                        changes.c.seq > cursor,
                    )
                )
            )
        ).scalar_one()
    )


async def _members(conn: AsyncConnection, collection_id: uuid.UUID) -> List[Dict[str, Any]]:
    rows = await conn.execute(
        select(members.c.user_id, profiles.c.display_name, members.c.role, members.c.joined_at)
        .select_from(members.outerjoin(profiles, profiles.c.user_id == members.c.user_id))
        .where(members.c.collection_id == collection_id, members.c.role.in_(ACTIVE_ROLES))
        .order_by(members.c.joined_at, members.c.user_id)
    )
    return [
        {"user_id": str(r.user_id), "display_name": r.display_name, "role": r.role, "joined_at": _time(r.joined_at)}
        for r in rows
    ]


async def _pages(conn: AsyncConnection, collection_id: uuid.UUID, cursor: int, live_only: bool) -> List[Any]:
    """The pages written or deleted after the cursor, each once, with the
    `seq` of its last change, in that order, at most PAGE_LIMIT + 1 (the
    extra one says there are more). A page whose last change is not in
    shared_pages was deleted; `live_only` (a resync) leaves those out."""
    last = (
        select(changes.c.ref_id.label("ref_id"), func.max(changes.c.seq).label("change_seq"))
        .where(changes.c.collection_id == collection_id, changes.c.kind == "page", changes.c.seq > cursor)
        .group_by(changes.c.ref_id)
        .subquery()
    )
    query = (
        select(last.c.ref_id, last.c.change_seq, *pages.c)
        .select_from(last.outerjoin(pages, and_(pages.c.id == last.c.ref_id, pages.c.collection_id == collection_id)))
        .order_by(last.c.change_seq)
        .limit(PAGE_LIMIT + 1)
    )
    if live_only:
        query = query.where(pages.c.id.is_not(None))
    return list(await conn.execute(query))


async def _page_ids(conn: AsyncConnection, collection_id: uuid.UUID) -> List[str]:
    rows = await conn.execute(select(pages.c.id).where(pages.c.collection_id == collection_id).order_by(pages.c.id))
    return [str(page_id) for page_id in rows.scalars()]


async def _editing(conn: AsyncConnection, collection_ids: List[uuid.UUID], now: dt.datetime) -> Dict[uuid.UUID, list]:
    """Presence rows still running, of members still in, by collection."""
    found: Dict[uuid.UUID, list] = {collection_id: [] for collection_id in collection_ids}
    if not collection_ids:
        return found
    rows = await conn.execute(
        select(pages.c.collection_id, presence.c.page_id, presence.c.user_id, presence.c.until)
        .select_from(
            presence.join(pages, pages.c.id == presence.c.page_id).join(
                members,
                and_(members.c.collection_id == pages.c.collection_id, members.c.user_id == presence.c.user_id),
            )
        )
        .where(
            pages.c.collection_id.in_(collection_ids),
            members.c.role.in_(ACTIVE_ROLES),
            presence.c.until > now,
        )
        .order_by(presence.c.page_id, presence.c.user_id)
    )
    for row in rows:
        found[row.collection_id].append(
            {"page_id": str(row.page_id), "user_id": str(row.user_id), "until": _time(row.until)}
        )
    return found


async def _pages_after(conn: AsyncConnection, collection_id: uuid.UUID, cursor: int, live_only: bool) -> bool:
    """Whether _pages would find any."""
    query = select(changes.c.ref_id).where(
        changes.c.collection_id == collection_id, changes.c.kind == "page", changes.c.seq > cursor
    )
    if live_only:
        query = query.where(
            exists().where(pages.c.id == changes.c.ref_id, pages.c.collection_id == collection_id)
        )
    return (await conn.execute(query.limit(1))).first() is not None


def _doc_bytes(doc: Any) -> int:
    return len(json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


class _Budget:
    """What is left of ANSWER_BYTES for the docs of this answer."""

    def __init__(self) -> None:
        self.left = ANSWER_BYTES
        self.used = False

    def take(self, size: int) -> bool:
        """The first page of an answer always fits, so every answer moves on."""
        if self.used and size > self.left:
            self.left = 0
            return False
        self.left -= size
        self.used = True
        return True


async def _collection(
    conn: AsyncConnection, row: Any, cursor: Optional[int], editing: list, budget: _Budget
) -> Dict[str, Any]:
    """One collection's changes after the cursor (None: the phone has none)."""
    seq = row.seq
    resync = False
    if cursor is None:
        cursor = 0
    elif cursor > seq:
        # Not the collection the phone knew: start again.
        cursor, resync = 0, True
    if cursor < seq and not resync:
        resync = not await _kept_since(conn, row.id, cursor, seq)
    send_members = cursor == 0 or resync or (cursor < seq and await _member_changed(conn, row.id, cursor))
    found: List[Any] = []
    has_more = False
    if cursor < seq and budget.left > 0:
        found = await _pages(conn, row.id, cursor, live_only=resync)
        has_more = len(found) > PAGE_LIMIT
        found = found[:PAGE_LIMIT]
        for i, page in enumerate(found):
            if not budget.take(0 if page.id is None else _doc_bytes(page.doc)):
                found, has_more = found[:i], True
                break
    elif cursor < seq:
        # The answer is full: the pages wait for the next call, from this cursor.
        has_more = await _pages_after(conn, row.id, cursor, live_only=resync)
    entries = [
        {"id": str(page.ref_id), "seq": page.change_seq, "deleted": True}
        if page.id is None
        else sharing_pages.page_answer(page, page.change_seq)
        for page in found
    ]
    if has_more:
        next_seq = found[-1].change_seq if found else cursor
    else:
        next_seq = seq
    return {
        "id": str(row.id),
        "title": row.title,
        "owner_id": str(row.owner_id),
        "cover_page_id": str(row.cover_page_id) if row.cover_page_id else None,
        "role": row.role,
        "seq": next_seq,
        "members": await _members(conn, row.id) if send_members else None,
        "pages": entries,
        "has_more": has_more,
        "resync": resync,
        "page_ids": await _page_ids(conn, row.id) if resync else None,
        "editing": editing,
    }


async def _removed(conn: AsyncConnection, user_id: uuid.UUID, gone: List[uuid.UUID]) -> List[Dict[str, str]]:
    """Why each of these collections is no longer the caller's: deleted
    (no row), removed (role `removed`) or left (no member row)."""
    if not gone:
        return []
    alive = set((await conn.execute(select(collections.c.id).where(collections.c.id.in_(gone)))).scalars())
    removed = set(
        (
            await conn.execute(
                select(members.c.collection_id).where(
                    members.c.collection_id.in_(gone), members.c.user_id == user_id, members.c.role == "removed"
                )
            )
        ).scalars()
    )
    answer = []
    for collection_id in sorted(gone, key=str):
        why = "deleted" if collection_id not in alive else "removed" if collection_id in removed else "left"
        answer.append({"id": str(collection_id), "why": why})
    return answer


@router.post("/shared/sync")
async def sync(body: SyncBody, request: Request, user_id: uuid.UUID = Depends(current_user)):
    """Route 5 (design 5.1): what changed in each of the caller's
    collections since the cursor sent for it. Reads only."""
    async with request.app.state.engine.begin() as conn:
        # One snapshot for the whole answer; the first statement takes it.
        await conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
        now = (await conn.execute(select(func.now()))).scalar_one()
        mine = list(
            await conn.execute(
                select(
                    collections.c.id,
                    collections.c.title,
                    collections.c.owner_id,
                    collections.c.cover_page_id,
                    collections.c.seq,
                    members.c.role,
                )
                .select_from(members.join(collections, collections.c.id == members.c.collection_id))
                .where(members.c.user_id == user_id, members.c.role.in_(ACTIVE_ROLES))
                .order_by(collections.c.id)
            )
        )
        editing = await _editing(conn, [row.id for row in mine], now)
        budget = _Budget()
        answer = [await _collection(conn, row, body.cursors.get(row.id), editing[row.id], budget) for row in mine]
        ids = {row.id for row in mine}
        removed = await _removed(conn, user_id, [c for c in body.cursors if c not in ids])
        blocked = (
            await conn.execute(
                select(blocks.c.blocked_id).where(blocks.c.blocker_id == user_id).order_by(blocks.c.blocked_id)
            )
        ).scalars()
        blocked_ids = [str(b) for b in blocked]
    return {
        "collections": answer,
        "removed": removed,
        "blocked_user_ids": blocked_ids,
        "server_time": _time(now),
    }
