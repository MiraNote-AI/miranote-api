"""Shared collections: profiles, collections, members, invite links and
join (collaboration v0, api #174). The collaboration design
(MiraNote-AI/.github#40), sections 1.1-1.3, 3, 6.2 routes 1-4 and 6-12,
6.3 and 6.5. Pages and files are in sharing_pages.py (api #175), sync in
sharing_sync.py (api #176), what leaves with a person who leaves, is
removed or deletes their account in sharing_purge.py (api #177), and
reports, blocks and the moderation webhook in sharing_safety.py and
sharing_webhook.py (api #178).

    GET    /shared/profile                                -> {"display_name"}
    PUT    /shared/profile               {display_name}   -> the same
    PUT    /shared/collections/{id}      {title}          -> 201 created / 200 renamed
    DELETE /shared/collections/{id}                       -> 204; its files are queued
    PATCH  /shared/collections/{id}/members/{user_id}  {role}  -> the member
    DELETE /shared/collections/{id}/members/{user_id}     -> 204: leave (self) or remove
    POST   /shared/collections/{id}/owner {user_id}       -> ownership to an editor
    POST   /shared/collections/{id}/links {role, reset}   -> the live link of that role
    DELETE /shared/collections/{id}/links/{link_id}       -> 204, revoked
    GET    /shared/links/{token}         public           -> the link's preview
    POST   /shared/links/{token}/join    {display_name?}  -> {"collection_id", "role"}

Every route but the preview depends on current_user. Errors are
{"reason", "detail"} (design 6.2): 404 not_found for an id the caller
cannot see, 403 not_member for a collection the caller is not (or no
longer) in, 403 forbidden_role when their role does not allow the action
(RIGHTS below, design 3). A suspended user (api #178) gets 403 suspended
on every route that adds or changes content, names or membership (writer).

Every write to a collection first locks its row (FOR NO KEY UPDATE), then
checks the caller's role, then writes; each change it makes takes the next
change number from that row (`seq`) and writes a shared_changes row, in the
same transaction (design 4.1). The row lock orders joins against the member
limit, link fetches and resets against each other, and every membership
change against the others.

The rate limits (design 6.5) are in this process's memory (A5): a second
machine has its own. Every signed-in /shared/* call counts against 300 a
minute per user (count_call, api #176). The preview's per-IP limit takes the address from
cloudflared's header on loopback only (client_ip). The counts behind the
collection limits come from the database. Tokens never reach a log line
(main.py writes the preview's path without it).
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import ipaddress
import logging
import math
import re
import time
import unicodedata
import uuid
from collections import deque
from typing import Any, Callable, Deque, Dict, Optional, Tuple

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import delete, func, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncConnection

import auth
import sharing_purge
import storage
from auth import current_user
from models import User
from sharing_models import (
    SharedAsset,
    SharedBlock,
    SharedChange,
    SharedCollection,
    SharedLink,
    SharedMember,
    SharedPage,
    SharedProfile,
)

log = logging.getLogger("accounts.sharing")

router = APIRouter()
# The preview (route 11): public, so outside the per-user call limit.
public_router = APIRouter()

users = User.__table__
profiles = SharedProfile.__table__
collections = SharedCollection.__table__
members = SharedMember.__table__
links = SharedLink.__table__
pages = SharedPage.__table__
assets = SharedAsset.__table__
changes = SharedChange.__table__
blocks = SharedBlock.__table__

SHARE_URL = "https://share.miranote.app/s/"
LINK_TTL = dt.timedelta(days=14)  # Q14
MAX_MEMBERS = 10  # Q13, the owner included
MAX_OWNED = 50  # design 6.5
MAX_JOINED = 100  # memberships as editor or viewer
NAME_MAX = 40
TITLE_MAX = 80

ACTIVE_ROLES = ("owner", "editor", "viewer")
LINK_ROLES = ("editor", "viewer")

# --- Rights: design 3, one action per row of its table ------------------------

VIEW = "view"  # see pages, play voice clips
ADD_PAGE = "add_page"  # add pages, start together pages
EDIT_OWN_PAGES = "edit_own_pages"  # edit or delete their own pages
EDIT_TOGETHER_PAGES = "edit_together_pages"
DELETE_ANY_PAGE = "delete_any_page"
SHARE_LINK = "share_link"  # get the existing editor / viewer link
RESET_LINK = "reset_link"  # reset or revoke a link
MANAGE_MEMBERS = "manage_members"  # change roles, remove someone
RENAME = "rename"  # rename, set cover
DELETE_COLLECTION = "delete_collection"
TRANSFER = "transfer"  # name a new owner
LEAVE = "leave"
REPORT = "report"  # report, block

# The owner cannot LEAVE: design 3 has them name a new owner (TRANSFER)
# or delete the collection first, so their leave answers 409
# owner_must_transfer. A `removed` member, like a stranger, has no rights:
# 403 not_member. The page actions are for api #175.
RIGHTS: Dict[str, frozenset] = {
    "owner": frozenset({
        VIEW, ADD_PAGE, EDIT_OWN_PAGES, EDIT_TOGETHER_PAGES, DELETE_ANY_PAGE, SHARE_LINK, RESET_LINK,
        MANAGE_MEMBERS, RENAME, DELETE_COLLECTION, TRANSFER, REPORT,
    }),
    "editor": frozenset({VIEW, ADD_PAGE, EDIT_OWN_PAGES, EDIT_TOGETHER_PAGES, SHARE_LINK, LEAVE, REPORT}),
    "viewer": frozenset({VIEW, LEAVE, REPORT}),
}


# --- Errors -------------------------------------------------------------------


class ShareError(Exception):
    """An error answer, {"reason", "detail"} (design 6.2), with any `extra`
    fields flat beside them (current_version, used and limit: api #175).
    Raised inside a transaction, it also rolls that transaction back."""

    def __init__(
        self,
        status: int,
        reason: str,
        detail: str,
        headers: Optional[Dict[str, str]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(reason)
        self.status = status
        self.reason = reason
        self.detail = detail
        self.headers = headers
        self.extra = extra or {}


async def share_error_handler(request: Request, exc: ShareError) -> JSONResponse:
    body = dict(exc.extra, reason=exc.reason, detail=exc.detail)
    return JSONResponse(body, status_code=exc.status, headers=exc.headers)


def invalid_request(exc: RequestValidationError) -> JSONResponse:
    """A body or path that does not parse, on a /shared/* route, in the same
    shape. Where and what kind only: pydantic's errors also carry the input."""
    errors = exc.errors()
    first = errors[0] if errors else {}
    where = ".".join(str(part) for part in first.get("loc", ()))
    return JSONResponse(
        {"reason": "invalid_request", "detail": "{}: {}".format(where or "request", first.get("type", "invalid"))},
        status_code=422,
    )


# Generic on purpose: they say nothing about the collection (issue #174).
NOT_FOUND_DETAIL = "Not found."
GONE_DETAIL = "This link no longer works."


def _not_found() -> ShareError:
    return ShareError(404, "not_found", NOT_FOUND_DETAIL)


def _gone(reason: str) -> ShareError:
    return ShareError(410, reason, GONE_DETAIL)


def _check(role: Optional[str], action: str) -> None:
    """The one rights check every collection route uses."""
    if role not in RIGHTS:
        raise ShareError(403, "not_member", "You are not a member of this collection.")
    if action not in RIGHTS[role]:
        raise ShareError(403, "forbidden_role", "Your role in this collection does not allow this.")


def _owner_must_transfer() -> ShareError:
    return ShareError(409, "owner_must_transfer", "Name an editor as the new owner first, or delete the collection.")


# --- Link tokens (design 6.3) ---------------------------------------------------

MAC_BYTES = 16
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _mac(key: bytes, link_id: uuid.UUID) -> bytes:
    return hmac.new(key, link_id.bytes, hashlib.sha256).digest()[:MAC_BYTES]


def make_token(key: bytes, link_id: uuid.UUID) -> str:
    """base64url(link_id[16] || HMAC-SHA256(key, link_id)[:16]): 43
    characters. Nothing secret is stored: the server rebuilds it."""
    return _b64url(link_id.bytes + _mac(key, link_id))


def read_token(key: bytes, token: str) -> Optional[uuid.UUID]:
    """The link id in a token this key made, or None."""
    if not _TOKEN.fullmatch(token):
        return None
    raw = base64.urlsafe_b64decode(token + "=")
    # One spelling per token: the last character has two spare bits.
    if _b64url(raw) != token:
        return None
    link_id = uuid.UUID(bytes=raw[:16])
    if not hmac.compare_digest(raw[16:], _mac(key, link_id)):
        return None
    return link_id


def link_url(key: bytes, link_id: uuid.UUID) -> str:
    return SHARE_URL + make_token(key, link_id)


# --- Rate limits (design 6.5) -------------------------------------------------


class RateLimiter:
    """At most `limit` hits per key in any `window` seconds (a sliding log),
    in this process's memory (A5)."""

    # Past this many keys, a hit first drops the keys with no hit in the window.
    SWEEP_AT = 10_000

    def __init__(self, limit: int, window: float, clock: Callable[[], float] = time.monotonic):
        self.limit = limit
        self.window = window
        self.clock = clock
        self._hits: Dict[str, Deque[float]] = {}

    def hit(self, key: str) -> Optional[int]:
        """Counts a hit and returns None, or, over the limit, counts nothing
        and returns the seconds until the next hit is allowed."""
        now = self.clock()
        hits = self._hits.setdefault(key, deque())
        while hits and hits[0] <= now - self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return max(1, math.ceil(hits[0] + self.window - now))
        hits.append(now)
        if len(self._hits) > self.SWEEP_AT:
            for stale in [k for k, v in self._hits.items() if not v or v[-1] <= now - self.window]:
                del self._hits[stale]
        return None


JOINS_PER_HOUR = 30
RESETS_PER_DAY = 20
LOOKUPS_PER_MINUTE = 60
WRITES_PER_MINUTE = 60  # page writes (api #175)
CALLS_PER_MINUTE = 300  # every signed-in /shared/* call, sync included (api #176)
REPORTS_PER_DAY = 20  # reports stored (api #178)


class Limits:
    """The per-process limiters; main.py keeps one on app.state."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.joins = RateLimiter(JOINS_PER_HOUR, 3600, clock)  # per user
        self.resets = RateLimiter(RESETS_PER_DAY, 86400, clock)  # per user
        self.lookups = RateLimiter(LOOKUPS_PER_MINUTE, 60, clock)  # per IP, the public preview
        # Per user: routes 13, 15 and 16. Not 17: file registrations are
        # bounded by the file sizes and the quota (api #175).
        self.writes = RateLimiter(WRITES_PER_MINUTE, 60, clock)
        # Per user, every route that needs one (count_call).
        self.calls = RateLimiter(CALLS_PER_MINUTE, 60, clock)
        # Per user: reports that pass the checks (route 19, api #178).
        self.reports = RateLimiter(REPORTS_PER_DAY, 86400, clock)


def _limit(limiter: RateLimiter, key: str) -> None:
    retry_after = limiter.hit(key)
    if retry_after is not None:
        raise ShareError(
            429, "rate_limited", "Too many requests; try again later.", headers={"Retry-After": str(retry_after)}
        )


async def count_call(request: Request, user_id: uuid.UUID = Depends(current_user)) -> None:
    """300 calls a minute per user across the /shared/* routes (design
    6.5). main.py puts it on every sharing router but the public preview's
    (public_router), which counts per IP instead. FastAPI runs current_user
    once per request: the route's own Depends(current_user) reuses it. It
    runs before the body is read, so every call of a signed-in user counts,
    refused ones too; a call over the limit is not counted."""
    _limit(request.app.state.share_limits.calls, str(user_id))


async def writer(request: Request, user_id: uuid.UUID = Depends(current_user)) -> uuid.UUID:
    """current_user for the routes that add or change shared content, names
    or membership: profile, create and rename, role change, links, join,
    page save, presence and file registration. A user moderation suspended
    (shared_profiles.suspended_at, `sharing_admin suspend-user`, api #178)
    gets 403 suspended there. Reads, sync, reports, blocks and the routes
    that only take something away (leave, remove, transfer, revoke, page
    and collection delete) keep current_user, so a suspended user can still
    protect themselves and leave."""
    async with request.app.state.engine.connect() as conn:
        suspended = (
            await conn.execute(select(profiles.c.suspended_at).where(profiles.c.user_id == user_id))
        ).scalar_one_or_none()
    if suspended is not None:
        raise ShareError(403, "suspended", "Your sharing is suspended.")
    return user_id


# cloudflared runs on the same Mac as the service and connects from here.
LOOPBACK = frozenset({"127.0.0.1", "::1"})


def client_ip(request: Request) -> str:
    """The address the preview's per-IP limit counts.

    From a loopback peer, `CF-Connecting-IP` when it holds one address: the
    beta's cloudflared runs on the same Mac, connects from loopback and
    passes on that header, which Cloudflare sets to the visitor's address.
    From any other peer the header is ignored, since anyone can send it,
    and the peer counts. No other proxy's header is read (Fly's
    `Fly-Client-IP`: README, Sharing API, Client IP).

    The peer is the one uvicorn reports. With run.sh's flags uvicorn's proxy
    headers are on and trust 127.0.0.1, so a loopback request that carries
    `X-Forwarded-For` arrives with that header's last entry other than
    127.0.0.1 as its peer, and counts as that address."""
    peer = request.client.host if request.client else None
    if peer in LOOPBACK:
        forwarded = request.headers.get("cf-connecting-ip")
        if forwarded is not None:
            try:
                return str(ipaddress.ip_address(forwarded.strip()))
            except ValueError:
                pass  # not one address: the peer counts
    return peer or "unknown"


# --- Helpers ------------------------------------------------------------------


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _iso(value: Optional[dt.datetime]) -> Optional[str]:
    return value.isoformat() if value is not None else None


def _clean(value: Any, max_length: int) -> Optional[str]:
    """A name or title: a string, trimmed, 1-max_length characters (code
    points, as char_length counts them), no control characters or lone
    surrogates (Postgres refuses NUL and unpaired surrogates)."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not 1 <= len(value) <= max_length:
        return None
    if any(unicodedata.category(ch) in ("Cc", "Cs") for ch in value):
        return None
    return value


async def _lock_collection(conn: AsyncConnection, collection_id: uuid.UUID) -> Any:
    """The collection's row, locked until commit, or None. FOR NO KEY
    UPDATE, the lock `UPDATE ... SET seq` takes too: it waits for other
    writers of this collection but not for inserts that only reference it."""
    return (
        await conn.execute(
            select(collections).where(collections.c.id == collection_id).with_for_update(key_share=True)
        )
    ).one_or_none()


async def _role(conn: AsyncConnection, collection_id: uuid.UUID, user_id: uuid.UUID) -> Optional[str]:
    return (
        await conn.execute(
            select(members.c.role).where(members.c.collection_id == collection_id, members.c.user_id == user_id)
        )
    ).scalar_one_or_none()


async def _locked(conn: AsyncConnection, collection_id: uuid.UUID, user_id: uuid.UUID, action: str) -> Tuple[Any, str]:
    """Lock the collection, then check the caller's right to `action`: the
    role is read under the lock, so a concurrent role change or transfer is
    seen."""
    row = await _lock_collection(conn, collection_id)
    if row is None:
        raise _not_found()
    role = await _role(conn, collection_id, user_id)
    _check(role, action)
    return row, role  # type: ignore[return-value]


async def _log_changes(conn: AsyncConnection, collection_id: uuid.UUID, *refs: Tuple[str, uuid.UUID]) -> int:
    """One shared_changes row per (kind, ref_id), numbered from the
    collection's `seq` (design 4.1). Returns the last number."""
    last = (
        await conn.execute(
            update(collections)
            .where(collections.c.id == collection_id)
            .values(seq=collections.c.seq + len(refs))
            .returning(collections.c.seq)
        )
    ).scalar_one()
    first = last - len(refs) + 1
    await conn.execute(
        insert(changes),
        [
            {"collection_id": collection_id, "seq": first + i, "kind": kind, "ref_id": ref_id}
            for i, (kind, ref_id) in enumerate(refs)
        ],
    )
    return last


async def _lock_user(conn: AsyncConnection, user_id: uuid.UUID) -> None:
    """Orders one user's collection-limit checks. FOR NO KEY UPDATE, so
    inserts that reference the user (sessions, usage) do not wait. Taken
    after the collection's lock, never before one."""
    await conn.execute(select(users.c.id).where(users.c.id == user_id).with_for_update(key_share=True))


async def _owned(conn: AsyncConnection, user_id: uuid.UUID) -> int:
    return (
        await conn.execute(select(func.count()).select_from(collections).where(collections.c.owner_id == user_id))
    ).scalar_one()


async def _check_can_join_more(conn: AsyncConnection, user_id: uuid.UUID) -> None:
    await _lock_user(conn, user_id)
    joined = (
        await conn.execute(
            select(func.count())
            .select_from(members)
            .where(members.c.user_id == user_id, members.c.role.in_(LINK_ROLES))
        )
    ).scalar_one()
    if joined >= MAX_JOINED:
        raise ShareError(409, "collection_limit", "You are in as many shared collections as allowed.")


async def _member_count(conn: AsyncConnection, collection_id: uuid.UUID) -> int:
    return (
        await conn.execute(
            select(func.count())
            .select_from(members)
            .where(members.c.collection_id == collection_id, members.c.role.in_(ACTIVE_ROLES))
        )
    ).scalar_one()


async def _check_room(conn: AsyncConnection, collection_id: uuid.UUID) -> None:
    if await _member_count(conn, collection_id) >= MAX_MEMBERS:
        raise ShareError(409, "collection_full", "This collection has as many members as allowed.")


async def _member(conn: AsyncConnection, collection_id: uuid.UUID, user_id: uuid.UUID) -> Dict[str, Any]:
    row = (
        await conn.execute(
            select(members.c.user_id, members.c.role, members.c.joined_at, profiles.c.display_name)
            .select_from(members.outerjoin(profiles, profiles.c.user_id == members.c.user_id))
            .where(members.c.collection_id == collection_id, members.c.user_id == user_id)
        )
    ).one()
    return {
        "user_id": str(row.user_id),
        "role": row.role,
        "display_name": row.display_name,
        "joined_at": _iso(row.joined_at),
    }


async def _collection(conn: AsyncConnection, collection_id: uuid.UUID) -> Dict[str, Any]:
    row = (await conn.execute(select(collections).where(collections.c.id == collection_id))).one()
    return {
        "id": str(row.id),
        "title": row.title,
        "owner_id": str(row.owner_id),
        "seq": row.seq,
        "created_at": _iso(row.created_at),
        "updated_at": _iso(row.updated_at),
    }


def _link(request: Request, row: Any) -> Dict[str, Any]:
    return {
        "link_id": str(row.id),
        "role": row.role,
        "url": link_url(request.app.state.share_link_key, row.id),
        "expires_at": _iso(row.expires_at),
    }


def _check_link(link: Any, now: dt.datetime) -> None:
    """410 for a link that no longer works. A token whose MAC is valid was
    made here, and only a collection delete removes a link row, so a
    missing row means the collection was deleted."""
    if link is None:
        raise _gone("collection_deleted")
    if link.revoked_at is not None:
        raise _gone("link_revoked")
    if link.expires_at <= now:
        raise _gone("link_expired")


# --- Bodies -------------------------------------------------------------------
# Names, titles and roles are taken as they come and checked in the route,
# so a wrong type gets the route's own code (invalid_name, invalid_title,
# invalid_role) rather than invalid_request.


class ProfileBody(BaseModel):
    display_name: Any = None


class CollectionBody(BaseModel):
    title: Any = None


class RoleBody(BaseModel):
    role: Any = None


class OwnerBody(BaseModel):
    user_id: uuid.UUID


class LinkBody(BaseModel):
    role: Any = None
    reset: bool = False


class JoinBody(BaseModel):
    display_name: Any = None


def _valid_name(value: Any) -> str:
    name = _clean(value, NAME_MAX)
    if name is None:
        raise ShareError(422, "invalid_name", "A display name is 1-{} characters.".format(NAME_MAX))
    return name


def _valid_link_role(value: Any) -> str:
    if not isinstance(value, str) or value not in LINK_ROLES:
        raise ShareError(422, "invalid_role", "The role is editor or viewer.")
    return value


# --- 1, 2: the display name -------------------------------------------------------


@router.get("/shared/profile")
async def get_profile(request: Request, user_id: uuid.UUID = Depends(current_user)):
    async with request.app.state.engine.connect() as conn:
        name = (
            await conn.execute(select(profiles.c.display_name).where(profiles.c.user_id == user_id))
        ).scalar_one_or_none()
    return {"display_name": name}


@router.put("/shared/profile")
async def put_profile(body: ProfileBody, request: Request, user_id: uuid.UUID = Depends(writer)):
    """A new name writes one `member` change in each collection where the
    caller is owner, editor or viewer, so the other members' next sync
    brings it (api #176). Those collections are locked first, in id order,
    then the profile row, so two renames run one after the other."""
    name = _valid_name(body.display_name)
    stmt = pg_insert(profiles).values(user_id=user_id, display_name=name)
    stmt = stmt.on_conflict_do_update(
        index_elements=[profiles.c.user_id], set_={"display_name": name, "updated_at": func.now()}
    )
    async with request.app.state.engine.begin() as conn:
        mine = members.c.user_id == user_id, members.c.role.in_(ACTIVE_ROLES)
        locked = (
            await conn.execute(
                select(collections.c.id)
                .where(collections.c.id.in_(select(members.c.collection_id).where(*mine)))
                .order_by(collections.c.id)
                .with_for_update(key_share=True)
            )
        ).scalars().all()
        old = (
            await conn.execute(select(profiles.c.display_name).where(profiles.c.user_id == user_id).with_for_update())
        ).scalar_one_or_none()
        await conn.execute(stmt)
        if old != name and locked:
            # The roles again, under the locks.
            still = set(
                (
                    await conn.execute(
                        select(members.c.collection_id).where(*mine, members.c.collection_id.in_(locked))
                    )
                ).scalars()
            )
            for collection_id in [c for c in locked if c in still]:
                await _log_changes(conn, collection_id, ("member", user_id))
    return {"display_name": name}


# --- 3, 4: collections ----------------------------------------------------------


async def _create(conn: AsyncConnection, collection_id: uuid.UUID, user_id: uuid.UUID, title: str) -> bool:
    """Creates the collection with the caller as owner; False when the id
    exists by now (a parallel create of the same id, such as a retry)."""
    await _lock_user(conn, user_id)
    # After the user's lock: a retry of this create waited for the first
    # one, which may have committed the row (and must not count twice).
    if await _lock_collection(conn, collection_id) is not None:
        return False
    if await _owned(conn, user_id) >= MAX_OWNED:
        raise ShareError(409, "collection_limit", "You own as many shared collections as allowed.")
    created = (
        await conn.execute(
            pg_insert(collections)
            .values(id=collection_id, owner_id=user_id, title=title)
            .on_conflict_do_nothing(index_elements=[collections.c.id])
            .returning(collections.c.id)
        )
    ).scalar_one_or_none()
    if created is None:
        return False
    await conn.execute(insert(members).values(collection_id=collection_id, user_id=user_id, role="owner"))
    await _log_changes(conn, collection_id, ("collection", collection_id), ("member", user_id))
    return True


@router.put("/shared/collections/{collection_id}")
async def put_collection(
    collection_id: uuid.UUID, body: CollectionBody, request: Request, user_id: uuid.UUID = Depends(writer)
):
    """Creates (201, the caller is owner) or renames (200, owner only)."""
    title = _clean(body.title, TITLE_MAX)
    if title is None:
        raise ShareError(422, "invalid_title", "A title is 1-{} characters.".format(TITLE_MAX))
    created = False
    async with request.app.state.engine.begin() as conn:
        row = await _lock_collection(conn, collection_id)
        if row is None:
            created = await _create(conn, collection_id, user_id, title)
            if not created:
                row = await _lock_collection(conn, collection_id)
                if row is None:
                    raise _not_found()
        if not created:
            _check(await _role(conn, collection_id, user_id), RENAME)
            if row.title != title:
                await conn.execute(
                    update(collections)
                    .where(collections.c.id == collection_id)
                    .values(title=title, updated_at=func.now())
                )
                await _log_changes(conn, collection_id, ("collection", collection_id))
        answer = await _collection(conn, collection_id)
    if created:
        log.info("shared collection created", extra={"user_id": str(user_id), "collection_id": str(collection_id)})
        return JSONResponse(answer, status_code=201)
    return answer


@router.delete("/shared/collections/{collection_id}", status_code=204)
async def delete_collection(collection_id: uuid.UUID, request: Request, user_id: uuid.UUID = Depends(current_user)):
    """Owner only. Queues the R2 key of every file of the collection
    (c/<collection_id>/<asset_id>, design 4.1) in shared_asset_deletions,
    then deletes the collection; the foreign keys take its members, links,
    pages, files and changes. The R2 deletes themselves run in the hourly
    pass (api #175); nothing here calls R2."""
    async with request.app.state.engine.begin() as conn:
        await _locked(conn, collection_id, user_id, DELETE_COLLECTION)
        queued = (
            await conn.execute(
                text(
                    "INSERT INTO shared_asset_deletions (r2_key) "
                    "SELECT 'c/' || collection_id::text || '/' || id::text FROM shared_assets "
                    "WHERE collection_id = :c ON CONFLICT (r2_key) DO NOTHING"
                ),
                {"c": collection_id},
            )
        ).rowcount
        await conn.execute(delete(collections).where(collections.c.id == collection_id))
    log.info(
        "shared collection deleted",
        extra={"user_id": str(user_id), "collection_id": str(collection_id), "files_queued": queued},
    )
    return Response(status_code=204)


# --- 6, 7, 8: members -------------------------------------------------------------


@router.patch("/shared/collections/{collection_id}/members/{member_id}")
async def patch_member(
    collection_id: uuid.UUID,
    member_id: uuid.UUID,
    body: RoleBody,
    request: Request,
    user_id: uuid.UUID = Depends(writer),
):
    """Owner only: editor <-> viewer, or a removed member back in with a
    role (they count against the member limit again)."""
    role = _valid_link_role(body.role)
    async with request.app.state.engine.begin() as conn:
        await _locked(conn, collection_id, user_id, MANAGE_MEMBERS)
        current = await _role(conn, collection_id, member_id)
        if current is None:
            raise _not_found()
        if current == "owner":
            raise _owner_must_transfer()
        if current != role:
            if current == "removed":
                await _check_room(conn, collection_id)
                await _check_can_join_more(conn, member_id)
            await conn.execute(
                update(members)
                .where(members.c.collection_id == collection_id, members.c.user_id == member_id)
                .values(role=role)
            )
            await _log_changes(conn, collection_id, ("member", member_id))
            log.info(
                "shared member role changed",
                extra={"collection_id": str(collection_id), "user_id": str(member_id), "role": role},
            )
        return await _member(conn, collection_id, member_id)


@router.delete("/shared/collections/{collection_id}/members/{member_id}", status_code=204)
async def delete_member(
    collection_id: uuid.UUID, member_id: uuid.UUID, request: Request, user_id: uuid.UUID = Depends(current_user)
):
    """Oneself: leave (an editor or viewer; the owner names a new owner
    first). Someone else: the owner removes them -- their role becomes
    `removed`, so an old link no longer lets them in -- or, for someone
    already removed, deletes the row, which lets them join again. Then,
    in the same transaction, their content leaves the collection with them
    (Q3, design 9.2; api #177): sharing_purge.purge_user. The links they
    made stay: they are the collection's links, shared by others too."""
    async with request.app.state.engine.begin() as conn:
        if await _lock_collection(conn, collection_id) is None:
            raise _not_found()
        role = await _role(conn, collection_id, user_id)
        where = (members.c.collection_id == collection_id, members.c.user_id == member_id)
        if member_id == user_id:
            if role == "owner":
                raise _owner_must_transfer()
            _check(role, LEAVE)
            await conn.execute(delete(members).where(*where))
            event = "left"
        else:
            _check(role, MANAGE_MEMBERS)
            current = await _role(conn, collection_id, member_id)
            if current is None:
                raise _not_found()
            if current == "removed":
                await conn.execute(delete(members).where(*where))
                event = "allowed again"
            else:
                await conn.execute(update(members).where(*where).values(role="removed"))
                event = "removed"
        await _log_changes(conn, collection_id, ("member", member_id))
        purged = await sharing_purge.purge_user(conn, member_id, collection_id)
    log.info(
        "shared member " + event,
        extra=dict({k: v for k, v in purged.items() if v}, collection_id=str(collection_id), user_id=str(member_id)),
    )
    return Response(status_code=204)


@router.post("/shared/collections/{collection_id}/owner")
async def transfer_owner(
    collection_id: uuid.UUID, body: OwnerBody, request: Request, user_id: uuid.UUID = Depends(current_user)
):
    """Owner only, to an editor. The old owner becomes an editor, who can
    then leave (design 9.2)."""
    new_owner = body.user_id
    async with request.app.state.engine.begin() as conn:
        await _locked(conn, collection_id, user_id, TRANSFER)
        current = await _role(conn, collection_id, new_owner)
        if current is None:
            raise _not_found()
        if current != "editor":
            raise ShareError(409, "not_an_editor", "Ownership passes only to an editor.")
        await _lock_user(conn, new_owner)
        if await _owned(conn, new_owner) >= MAX_OWNED:
            raise ShareError(409, "collection_limit", "That member owns as many shared collections as allowed.")
        await conn.execute(
            update(collections)
            .where(collections.c.id == collection_id)
            .values(owner_id=new_owner, updated_at=func.now())
        )
        for member_id, role in ((new_owner, "owner"), (user_id, "editor")):
            await conn.execute(
                update(members)
                .where(members.c.collection_id == collection_id, members.c.user_id == member_id)
                .values(role=role)
            )
        await _log_changes(
            conn, collection_id, ("collection", collection_id), ("member", user_id), ("member", new_owner)
        )
    log.info(
        "shared collection ownership passed",
        extra={"collection_id": str(collection_id), "user_id": str(user_id), "new_owner_id": str(new_owner)},
    )
    return {"collection_id": str(collection_id), "owner_id": str(new_owner), "role": "editor"}


# --- 9, 10: links -----------------------------------------------------------------


@router.post("/shared/collections/{collection_id}/links")
async def post_link(
    collection_id: uuid.UUID, body: LinkBody, request: Request, user_id: uuid.UUID = Depends(writer)
):
    """The live link of that role, made when there is none (14 days).
    Owner and editors (Q5). `reset` (owner only) revokes the live link and
    makes a new one. The collection lock keeps one live link per role."""
    role = _valid_link_role(body.role)
    now = _now()
    async with request.app.state.engine.begin() as conn:
        _, caller_role = await _locked(conn, collection_id, user_id, SHARE_LINK)
        live = None
        if body.reset:
            _check(caller_role, RESET_LINK)
            _limit(request.app.state.share_limits.resets, str(user_id))
            await conn.execute(
                update(links)
                .where(links.c.collection_id == collection_id, links.c.role == role, links.c.revoked_at.is_(None))
                .values(revoked_at=now)
            )
        else:
            live = (
                await conn.execute(
                    select(links)
                    .where(
                        links.c.collection_id == collection_id,
                        links.c.role == role,
                        links.c.revoked_at.is_(None),
                        links.c.expires_at > now,
                    )
                    .order_by(links.c.created_at.desc())
                    .limit(1)
                )
            ).one_or_none()
        if live is None:
            live = (
                await conn.execute(
                    insert(links)
                    .values(collection_id=collection_id, role=role, created_by=user_id, created_at=now,
                            expires_at=now + LINK_TTL)
                    .returning(links)
                )
            ).one()
            log.info(
                "shared link made",
                extra={"collection_id": str(collection_id), "link_id": str(live.id), "reset": body.reset},
            )
    return _link(request, live)


@router.delete("/shared/collections/{collection_id}/links/{link_id}", status_code=204)
async def revoke_link(
    collection_id: uuid.UUID, link_id: uuid.UUID, request: Request, user_id: uuid.UUID = Depends(current_user)
):
    """Owner only. Revoking a revoked link is a 204 too."""
    async with request.app.state.engine.begin() as conn:
        await _locked(conn, collection_id, user_id, RESET_LINK)
        found = (
            await conn.execute(
                update(links)
                .where(links.c.id == link_id, links.c.collection_id == collection_id)
                .values(revoked_at=func.coalesce(links.c.revoked_at, _now()))
                .returning(links.c.id)
            )
        ).scalar_one_or_none()
        if found is None:
            raise _not_found()
    log.info("shared link revoked", extra={"collection_id": str(collection_id), "link_id": str(link_id)})
    return Response(status_code=204)


# --- 11, 12: the preview and join -----------------------------------------------------


async def _cover_url(request: Request, conn: AsyncConnection, collection: Any) -> Optional[str]:
    """A 1 h GET URL (design 6.3) for the snapshot of the cover page, or of
    the newest page that has one when no cover is set; None without one,
    or without storage. Signed here, with no call to R2."""
    store = request.app.state.storage
    if store is None:
        return None
    query = (
        select(assets.c.id)
        .select_from(pages.join(assets, assets.c.id == pages.c.snapshot_asset_id))
        .where(
            pages.c.collection_id == collection.id,
            assets.c.collection_id == collection.id,
            assets.c.state == "ready",
        )
    )
    if collection.cover_page_id is not None:
        query = query.where(pages.c.id == collection.cover_page_id)
    else:
        query = query.order_by(pages.c.created_at.desc(), pages.c.id).limit(1)
    snapshot = (await conn.execute(query)).scalar_one_or_none()
    if snapshot is None:
        return None
    return store.presign_get(storage.object_key(collection.id, snapshot))


async def _optional_user(request: Request, authorization: Optional[str]) -> Optional[uuid.UUID]:
    """The caller when they send a valid access token; anyone else is
    anonymous here (an expired token gets the public answer, not a 401)."""
    if not authorization:
        return None
    try:
        return await auth.current_user(request, authorization)
    except HTTPException:
        return None


@public_router.get("/shared/links/{token}")
async def preview_link(token: str, request: Request, authorization: Optional[str] = Header(None)):
    """Public, auth optional. The collection's title, owner name, counts
    and cover image for the join sheet, and whether the caller is already a
    member."""
    _limit(request.app.state.share_limits.lookups, client_ip(request))
    link_id = read_token(request.app.state.share_link_key, token)
    if link_id is None:
        raise _not_found()
    async with request.app.state.engine.connect() as conn:
        link = (await conn.execute(select(links).where(links.c.id == link_id))).one_or_none()
        _check_link(link, _now())
        collection = (await conn.execute(select(collections).where(collections.c.id == link.collection_id))).one()
        owner_name = (
            await conn.execute(select(profiles.c.display_name).where(profiles.c.user_id == collection.owner_id))
        ).scalar_one_or_none()
        member_count = await _member_count(conn, collection.id)
        page_count = (
            await conn.execute(
                select(func.count()).select_from(pages).where(pages.c.collection_id == collection.id)
            )
        ).scalar_one()
        cover_url = await _cover_url(request, conn, collection)
        viewer = await _optional_user(request, authorization)
        member = viewer is not None and await _role(conn, collection.id, viewer) in ACTIVE_ROLES
    return {
        "collection": {
            "title": collection.title,
            "owner_name": owner_name,
            "member_count": member_count,
            "page_count": page_count,
            "cover_url": cover_url,
        },
        "role": link.role,
        "expires_at": _iso(link.expires_at),
        "member": member,
    }


@router.post("/shared/links/{token}/join")
async def join(
    token: str,
    request: Request,
    body: Optional[JoinBody] = None,
    user_id: uuid.UUID = Depends(writer),
):
    """Joins with the link's role. A suspended user gets 403 suspended
    before anything else (writer). A member already in gets their own role
    back, whatever the link. Otherwise, in this order: 410 for a link that
    no longer works, 403 cannot_join when the owner removed or blocked the
    caller, 409 collection_full, 409 collection_limit, then 409
    profile_required when the caller has no display name and sent none."""
    _limit(request.app.state.share_limits.joins, str(user_id))
    link_id = read_token(request.app.state.share_link_key, token)
    if link_id is None:
        raise _not_found()
    now = _now()
    async with request.app.state.engine.begin() as conn:
        collection_id = (
            await conn.execute(select(links.c.collection_id).where(links.c.id == link_id))
        ).scalar_one_or_none()
        if collection_id is None:
            raise _gone("collection_deleted")
        collection = await _lock_collection(conn, collection_id)
        if collection is None:
            raise _gone("collection_deleted")
        role = await _role(conn, collection_id, user_id)
        if role in ACTIVE_ROLES:
            return {"collection_id": str(collection_id), "role": role}
        # Read again under the collection's lock: a reset or revoke that
        # committed while this join waited is seen here.
        link = (await conn.execute(select(links).where(links.c.id == link_id))).one_or_none()
        _check_link(link, now)
        blocked = (
            await conn.execute(
                select(blocks.c.blocker_id).where(
                    blocks.c.blocker_id == collection.owner_id, blocks.c.blocked_id == user_id
                )
            )
        ).first()
        if role == "removed" or blocked is not None:
            raise ShareError(403, "cannot_join", "You can't join this collection.")
        await _check_room(conn, collection_id)
        await _check_can_join_more(conn, user_id)
        has_profile = (
            await conn.execute(select(profiles.c.user_id).where(profiles.c.user_id == user_id))
        ).first() is not None
        if not has_profile:
            if body is None or body.display_name is None:
                raise ShareError(409, "profile_required", "Choose a display name first.")
            await conn.execute(
                pg_insert(profiles)
                .values(user_id=user_id, display_name=_valid_name(body.display_name))
                .on_conflict_do_nothing(index_elements=[profiles.c.user_id])
            )
        await conn.execute(
            insert(members).values(collection_id=collection_id, user_id=user_id, role=link.role, via_link_id=link.id)
        )
        await conn.execute(update(links).where(links.c.id == link.id).values(join_count=links.c.join_count + 1))
        await _log_changes(conn, collection_id, ("member", user_id))
    log.info(
        "shared collection joined",
        extra={"collection_id": str(collection_id), "user_id": str(user_id), "link_id": str(link.id)},
    )
    return {"collection_id": str(collection_id), "role": link.role}
