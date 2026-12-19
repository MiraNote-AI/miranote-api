"""Reports and blocks (collaboration v0, api #178): the collaboration
design (MiraNote-AI/.github#40) section 11 and 6.2 routes 19-20, for App
Review Guideline 1.2 (user-generated content).

    POST   /shared/reports  {collection_id?, page_id?, user_id?, reason, note?, link_token?}
                                           -> 202 {"report_id"}
    PUT    /shared/blocks/{user_id}        -> 204
    DELETE /shared/blocks/{user_id}        -> 204
    GET    /shared/blocks                  -> {"blocks": [{"user_id", "display_name"}]}

A report is stored, then posted to the moderation webhook after its
transaction commits (sharing_webhook.py); the moderator reads it and acts
with `python -m sharing_admin` (sharing_admin.py). The reporter must be a
member of the collection, or send a working link of it (`link_token`, the
token of route 11: the join sheet's report). With `link_token`,
`collection_id` may be left out: the collection is the link's (api #188;
route 11 does not give the id). 20 reports a day per user.

A block is the blocker's own: their phone hides the blocked user's pages
and elements (sync sends `blocked_user_ids`, api #176), and the blocked
user cannot join a collection the blocker owns (route 12, api #174). In
every collection the blocker owns, the blocked user is also removed, as
the owner's remove does (route 7): role `removed`, a `member` change, and
their content leaves with them (sharing_purge.purge_user). Unblocking
does not bring them back; the owner can (route 6 or 7).

These routes keep current_user, not sharing.writer: a suspended user can
still report and block.
"""

from __future__ import annotations

import logging
import unicodedata
import uuid
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import delete, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

import sharing
import sharing_purge
import sharing_webhook
from auth import current_user
from sharing import REPORT, ShareError
from sharing_models import SharedReport

log = logging.getLogger("accounts.sharing")

router = APIRouter()

users = sharing.users
profiles = sharing.profiles
collections = sharing.collections
members = sharing.members
links = sharing.links
pages = sharing.pages
blocks = sharing.blocks
reports = SharedReport.__table__

# Design 11: spam, nudity or sexual content, harassment or hate, violence
# or self-harm, other; the app's six codes (issue #178).
REASONS = ("spam", "sexual", "harassment", "violence", "self_harm", "other")
NOTE_MAX = 500  # characters (code points), as the table's CHECK counts them
# Line breaks and tabs may be in a note; no other control character.
NOTE_CONTROLS = frozenset("\n\r\t")


class ReportBody(BaseModel):
    # Left out from the join sheet, which has only the link (api #188).
    collection_id: Optional[uuid.UUID] = None
    page_id: Optional[uuid.UUID] = None
    user_id: Optional[uuid.UUID] = None
    # Taken as they come and checked in the route, for its own codes.
    reason: Any = None
    note: Any = None
    link_token: Optional[str] = None


def _note(value: Any) -> Optional[str]:
    """The note trimmed, or None when there is none; 422 invalid_note when
    it is not text, is over 500 characters, or holds a control character
    other than a line break or tab (NUL and lone surrogates would fail the
    insert)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise _invalid_note()
    value = value.strip()
    if len(value) > NOTE_MAX:
        raise _invalid_note()
    if any(unicodedata.category(ch) in ("Cc", "Cs") and ch not in NOTE_CONTROLS for ch in value):
        raise _invalid_note()
    return value or None


def _invalid_note() -> ShareError:
    return ShareError(422, "invalid_note", "A note is at most {} characters.".format(NOTE_MAX))


# --- 19: reports -------------------------------------------------------------------


@router.post("/shared/reports")
async def post_report(
    body: ReportBody, request: Request, background: BackgroundTasks, user_id: uuid.UUID = Depends(current_user)
):
    """Stores the report and answers 202 {"report_id"}; the webhook post
    runs after the answer (sharing_webhook.post_after_commit). In order:
    422 invalid_reason, 422 invalid_note; 422 invalid_request without
    collection_id or link_token; 404 for an unknown collection id, or,
    with link_token alone, 403 not_member for a link that does not work
    (a bad token, revoked, expired, its collection deleted: one answer);
    403 not_member unless the caller is owner, editor or viewer, or sends
    a working link of this collection; 404 for a page not in the
    collection or a user id with no account; then 429 rate_limited past
    20 stored reports a day."""
    if not isinstance(body.reason, str) or body.reason not in REASONS:
        raise ShareError(422, "invalid_reason", "The reason is one of: {}.".format(", ".join(REASONS)))
    note = _note(body.note)
    if body.collection_id is None and body.link_token is None:
        # The answer such a body got when collection_id was required.
        raise ShareError(422, "invalid_request", "body.collection_id: missing")
    async with request.app.state.engine.begin() as conn:
        linked = await _link_collection(request, conn, body.link_token)
        collection_id = body.collection_id
        if collection_id is None:
            # The join sheet's report (api #188): the link's collection.
            if linked is None:
                sharing._check(None, REPORT)  # 403 not_member, a stranger's answer
            collection_id = linked
        else:
            found = (
                await conn.execute(select(collections.c.id).where(collections.c.id == collection_id))
            ).scalar_one_or_none()
            if found is None:
                raise sharing._not_found()
        role = await sharing._role(conn, collection_id, user_id)
        if role not in sharing.RIGHTS and linked == collection_id:
            via = "link"
        else:
            sharing._check(role, REPORT)
            via = "member"
        if body.page_id is not None:
            page = (
                await conn.execute(
                    select(pages.c.id).where(pages.c.id == body.page_id, pages.c.collection_id == collection_id)
                )
            ).scalar_one_or_none()
            if page is None:
                raise sharing._not_found()
        if body.user_id is not None:
            account = (await conn.execute(select(users.c.id).where(users.c.id == body.user_id))).scalar_one_or_none()
            if account is None:
                raise sharing._not_found()
        sharing._limit(request.app.state.share_limits.reports, str(user_id))
        report_id = (
            await conn.execute(
                insert(reports)
                .values(
                    reporter_id=user_id,
                    collection_id=collection_id,
                    page_id=body.page_id,
                    reported_user_id=body.user_id,
                    reason=body.reason,
                    note=note,
                )
                .returning(reports.c.id)
            )
        ).scalar_one()
    log.info(
        "shared report stored",
        extra={"report_id": str(report_id), "user_id": str(user_id), "collection_id": str(collection_id),
               "reason": body.reason, "via": via},
    )
    background.add_task(
        sharing_webhook.post_after_commit, request.app.state.engine, request.app.state.report_webhook, report_id
    )
    return JSONResponse({"report_id": str(report_id)}, status_code=202)


async def _link_collection(request: Request, conn: Any, token: Optional[str]) -> Optional[uuid.UUID]:
    """The collection of the link `token` names, while that link works
    (route 11's checks, without its answers: the MAC, not revoked, not
    expired); else None. A token whose collection was deleted has no link
    row left, so it is None too, like a bad token."""
    if not token:
        return None
    link_id = sharing.read_token(request.app.state.share_link_key, token)
    if link_id is None:
        return None
    link = (await conn.execute(select(links).where(links.c.id == link_id))).one_or_none()
    if link is None or link.revoked_at is not None or link.expires_at <= sharing._now():
        return None
    return link.collection_id


# --- 20: blocks -------------------------------------------------------------------------


@router.put("/shared/blocks/{blocked_id}", status_code=204)
async def put_block(blocked_id: uuid.UUID, request: Request, user_id: uuid.UUID = Depends(current_user)):
    """Blocks the user (again is a 204 too). In each collection the caller
    owns where they are editor or viewer, they are removed as route 7
    does. Every collection the caller owns is locked first, in id order,
    so a join waiting on one of them then sees the block (403 cannot_join),
    and one that came first is removed. 404 for a user id with no account,
    422 invalid_request for oneself."""
    if blocked_id == user_id:
        raise ShareError(422, "invalid_request", "You can't block yourself.")
    removed = []
    async with request.app.state.engine.begin() as conn:
        account = (await conn.execute(select(users.c.id).where(users.c.id == blocked_id))).scalar_one_or_none()
        if account is None:
            raise sharing._not_found()
        owned = (
            await conn.execute(
                select(collections.c.id)
                .where(collections.c.owner_id == user_id)
                .order_by(collections.c.id)
                .with_for_update(key_share=True)
            )
        ).scalars().all()
        for collection_id in owned:
            if await sharing._role(conn, collection_id, blocked_id) not in sharing.LINK_ROLES:
                continue
            await conn.execute(
                update(members)
                .where(members.c.collection_id == collection_id, members.c.user_id == blocked_id)
                .values(role="removed")
            )
            await sharing._log_changes(conn, collection_id, ("member", blocked_id))
            await sharing_purge.purge_user(conn, blocked_id, collection_id)
            removed.append(str(collection_id))
        await conn.execute(
            pg_insert(blocks)
            .values(blocker_id=user_id, blocked_id=blocked_id)
            .on_conflict_do_nothing(index_elements=[blocks.c.blocker_id, blocks.c.blocked_id])
        )
    log.info(
        "shared user blocked",
        extra={"user_id": str(user_id), "blocked_id": str(blocked_id), "removed_from": removed},
    )
    return Response(status_code=204)


@router.delete("/shared/blocks/{blocked_id}", status_code=204)
async def delete_block(blocked_id: uuid.UUID, request: Request, user_id: uuid.UUID = Depends(current_user)):
    """Unblocks; 204 also when there was no block. A member the block
    removed stays removed (the owner can let them back, route 6 or 7)."""
    async with request.app.state.engine.begin() as conn:
        await conn.execute(delete(blocks).where(blocks.c.blocker_id == user_id, blocks.c.blocked_id == blocked_id))
    log.info("shared user unblocked", extra={"user_id": str(user_id), "blocked_id": str(blocked_id)})
    return Response(status_code=204)


@router.get("/shared/blocks")
async def get_blocks(request: Request, user_id: uuid.UUID = Depends(current_user)):
    """The users the caller blocked, newest first, with their display name
    (null without one)."""
    async with request.app.state.engine.connect() as conn:
        rows = (
            await conn.execute(
                select(blocks.c.blocked_id, profiles.c.display_name)
                .select_from(blocks.outerjoin(profiles, profiles.c.user_id == blocks.c.blocked_id))
                .where(blocks.c.blocker_id == user_id)
                .order_by(blocks.c.created_at.desc(), blocks.c.blocked_id)
            )
        ).all()
    return {"blocks": [{"user_id": str(row.blocked_id), "display_name": row.display_name} for row in rows]}
