"""Shared pages and files (collaboration v0, api #175). The collaboration
design (MiraNote-AI/.github#40), sections 2 (the author rules), 4.1-4.3,
6.2 routes 13-18, 6.3, 6.4 and 6.5.

    PUT    /shared/collections/{id}/pages/{page_id}
               {base_version, mode, doc, snapshot_asset_id, snapshot_stale?}
                                                       -> 201 / 200 {"version", "seq"}
    GET    /shared/collections/{id}/pages/{page_id}    -> the page, with doc and version
    DELETE /shared/collections/{id}/pages/{page_id}    -> 204; its files are queued
    PUT    /shared/collections/{id}/pages/{page_id}/presence {editing} -> 204
    POST   /shared/collections/{id}/assets
               {asset_id, page_id, kind, content_type, byte_size, sha256}
                                                       -> 201 {"upload"} / 200 {"ready": true}
    POST   /shared/collections/{id}/assets/urls {asset_ids} -> {"urls", "expires_at"}

The rights, errors, collection lock, change feed and rate limiter are
sharing.py's; a save, presence and a file registration refuse a suspended
user (sharing.writer, api #178). A file belongs to one page: the page_id
it was registered with, or the first page that saves it. A page save
checks the doc (4.2), HEADs each referenced file still pending in R2,
marks the page's files it no longer references, and writes the page and
one change, in one transaction under the collection's lock. Deleting a
page queues its files' R2 keys; the hourly pass deletes them in R2
(purge.py).

Files go straight between the phone and R2 with presigned URLs
(storage.py). Without the R2 settings, routes 17 and 18, and a save that
must HEAD a pending file, answer 503 storage_unavailable.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import math
import re
import uuid
from typing import Any, Dict, List, Literal, NamedTuple, Optional, Set, Tuple

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictBool, StrictInt, ValidationError
from sqlalchemy import delete, func, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncConnection

import sharing
import storage
from auth import current_user
from sharing import ADD_PAGE, DELETE_ANY_PAGE, EDIT_OWN_PAGES, EDIT_TOGETHER_PAGES, RIGHTS, VIEW, ShareError, writer
from sharing_models import SharedPresence

log = logging.getLogger("accounts.sharing")

router = APIRouter()

collections = sharing.collections
pages = sharing.pages
assets = sharing.assets
presence = SharedPresence.__table__

# --- Limits (design 6.5). Bytes are decimal, as the phone shows them. ------------

MB = 1_000_000
IMAGE_TYPES = frozenset({"image/jpeg", "image/png"})
# Per kind: the content types allowed and the largest file.
KINDS: Dict[str, Any] = {
    "photo": (IMAGE_TYPES, 8 * MB),
    "sticker": (IMAGE_TYPES, 8 * MB),
    "backdrop": (IMAGE_TYPES, 8 * MB),
    "audio": (frozenset({"audio/mp4"}), 20 * MB),
    "snapshot": (frozenset({"image/jpeg"}), 12 * MB),  # 720 px wide JPEG
}
QUOTA_BYTES = 1_000_000_000  # per uploader, pending files counted (Q13)
DOC_MAX_BYTES = 256_000  # the doc as compact UTF-8 JSON
BODY_MAX_BYTES = 1_000_000  # the request, read before parsing
MAX_ELEMENTS = 200
MAX_PAGES = 1000
MAX_URLS = 100
PRESENCE_TTL = dt.timedelta(seconds=45)  # design 2.3

DOC_FORMAT = 1
LOCAL_ONLY = ("isDraft", "hasBeenSaved", "savedAt")  # design 4.2: only saved pages are shared
ELEMENT_FILES = ("image", "sticker", "sound")  # the item kinds that name a file; "text" names none
ITEM_KINDS = frozenset(ELEMENT_FILES + ("text",))

_UUID = r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}"
UUID_TEXT = re.compile(_UUID)
FILE_NAME = re.compile(r"({})\.[A-Za-z0-9]{{1,10}}".format(_UUID))  # <asset_id>.<ext>
ISO_TIME = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})")
SHA256_HEX = re.compile(r"[0-9a-fA-F]{64}")


# --- Errors -------------------------------------------------------------------------


def _invalid_doc(detail: str) -> ShareError:
    return ShareError(422, "invalid_doc", detail)


def _asset_missing(detail: str) -> ShareError:
    return ShareError(422, "asset_missing", detail)


def _author_mismatch(detail: str) -> ShareError:
    return ShareError(422, "author_mismatch", detail)


def _doc_too_large() -> ShareError:
    return ShareError(413, "doc_too_large", "A page is at most {} KB.".format(DOC_MAX_BYTES // 1000))


def _storage_unavailable() -> ShareError:
    return ShareError(503, "storage_unavailable", "File storage is not available; try again later.")


def _invalid_request(exc: ValidationError) -> ShareError:
    """sharing.invalid_request's shape: where and what kind, never the input."""
    errors = exc.errors()
    first = errors[0] if errors else {}
    where = ".".join(["body"] + [str(part) for part in first.get("loc", ())])
    return ShareError(422, "invalid_request", "{}: {}".format(where, first.get("type", "invalid")))


# --- The page document (design 4.2) -----------------------------------------------------


def _uuid(value: Any) -> Optional[uuid.UUID]:
    """A uuid in its 36-character form, in either case (the phone writes
    upper case), or None."""
    if isinstance(value, str) and UUID_TEXT.fullmatch(value):
        return uuid.UUID(value)
    return None


def _time(value: Any) -> Optional[dt.datetime]:
    """ISO 8601 with a zone: the phone's `...T10:00:00.123Z`, or
    isoformat()'s `+00:00`, with 0-9 fraction digits."""
    match = ISO_TIME.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return None
    stamp, fraction, zone = match.groups()
    try:
        return dt.datetime.fromisoformat(
            "{}.{}{}".format(stamp, ((fraction or "") + "000000")[:6], "+00:00" if zone == "Z" else zone)
        )
    except ValueError:
        return None


def _storable(doc: Any) -> bool:
    """No NUL and no infinite or NaN number anywhere: Postgres's jsonb
    refuses them. (Lone surrogates fail the size check's encode.)"""
    stack = [doc]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            for key, item in value.items():
                if "\x00" in key:
                    return False
                stack.append(item)
        elif isinstance(value, list):
            stack.extend(value)
        elif isinstance(value, str):
            if "\x00" in value:
                return False
        elif isinstance(value, float) and not math.isfinite(value):
            return False
    return True


class Doc(NamedTuple):
    title: str
    memory_date: dt.datetime
    elements: List[uuid.UUID]
    authors: Dict[uuid.UUID, uuid.UUID]
    files: Set[uuid.UUID]


def _file_ref(name: Any, where: str) -> Optional[uuid.UUID]:
    if name is None or name == "":
        return None
    match = FILE_NAME.fullmatch(name) if isinstance(name, str) else None
    if match is None:
        raise _invalid_doc("{} is not <asset_id>.<ext>.".format(where))
    return uuid.UUID(match.group(1))


def check_doc(doc: Dict[str, Any]) -> Doc:
    """The checks that need no database: size, format, the local-only
    fields, the element limit, and the element, author and file ids. The
    layout itself is not looked at, and the doc is stored as given."""
    if not _storable(doc):
        raise _invalid_doc("The page holds a NUL character or a number JSON cannot hold.")
    try:
        size = len(json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    except UnicodeEncodeError:
        raise _invalid_doc("The page holds text that is not valid Unicode.") from None
    if size > DOC_MAX_BYTES:
        raise _doc_too_large()
    form = doc.get("format")
    if type(form) is not int or form != DOC_FORMAT:
        raise _invalid_doc("format must be {}.".format(DOC_FORMAT))
    memory = doc.get("memory")
    if not isinstance(memory, dict):
        raise _invalid_doc("memory must be an object.")
    local = [key for key in LOCAL_ONLY if key in memory or key in doc]
    if local:
        raise _invalid_doc("{} stays on the phone; a shared page leaves it out.".format(local[0]))
    title = memory.get("title")
    if not isinstance(title, str):
        raise _invalid_doc("memory.title must be a string.")
    memory_date = _time(memory.get("memoryDate"))
    if memory_date is None:
        raise _invalid_doc("memory.memoryDate must be an ISO 8601 time with a zone.")
    items = memory.get("items", [])
    if not isinstance(items, list):
        raise _invalid_doc("memory.items must be a list.")
    if len(items) > MAX_ELEMENTS:
        raise _invalid_doc("A page holds at most {} elements.".format(MAX_ELEMENTS))

    elements: List[uuid.UUID] = []
    files: Set[uuid.UUID] = set()
    for n, item in enumerate(items):
        element = _uuid(item.get("id")) if isinstance(item, dict) else None
        if element is None:
            raise _invalid_doc("memory.items[{}].id must be a uuid.".format(n))
        if element in elements:
            raise _invalid_doc("memory.items[{}].id is used twice.".format(n))
        elements.append(element)
        content = item.get("content")
        kind = content.get("kind") if isinstance(content, dict) else None
        if not isinstance(kind, str) or kind not in ITEM_KINDS:
            raise _invalid_doc("memory.items[{}].content.kind must be one of {}.".format(n, ", ".join(sorted(ITEM_KINDS))))
        if kind in ELEMENT_FILES:
            payload = content.get(kind)
            if not isinstance(payload, dict):
                raise _invalid_doc("memory.items[{}].content.{} must be an object.".format(n, kind))
            ref = _file_ref(payload.get("fileName"), "memory.items[{}].content.{}.fileName".format(n, kind))
            if ref is not None:
                files.add(ref)
    backdrop = _file_ref(memory.get("backgroundFileName"), "memory.backgroundFileName")
    if backdrop is not None:
        files.add(backdrop)

    raw_authors = doc.get("authors", {})
    if not isinstance(raw_authors, dict):
        raise _invalid_doc("authors must be an object.")
    authors: Dict[uuid.UUID, uuid.UUID] = {}
    for key, value in raw_authors.items():
        element, author = _uuid(key), _uuid(value)
        if element is None or author is None:
            raise _invalid_doc("authors maps element ids to user ids.")
        if element in authors:
            raise _invalid_doc("authors names an element twice.")
        authors[element] = author
    return Doc(title, memory_date, elements, authors, files)


def check_authors(doc: Doc, mode: str, page_author: uuid.UUID, saver: uuid.UUID,
                  before: Optional[Dict[uuid.UUID, uuid.UUID]]) -> None:
    """Design 4.2: authors names every element and no other. On an own page
    every element is the page author's. On a page made together, an
    element the stored version has keeps its author there, and any other
    element is the saver's."""
    if set(doc.authors) != set(doc.elements):
        raise _author_mismatch("authors must name every element of the page, and no other.")
    for element in doc.elements:
        if mode == "own":
            expected = page_author
        else:
            expected = (before or {}).get(element, saver)
        if doc.authors[element] != expected:
            raise _author_mismatch("Element {} is not by the author the page has for it.".format(element))


def _stored_authors(doc: Dict[str, Any]) -> Dict[uuid.UUID, uuid.UUID]:
    """The authors of the stored version, which passed check_doc."""
    return {uuid.UUID(k): uuid.UUID(v) for k, v in (doc.get("authors") or {}).items()}


# --- Bodies -------------------------------------------------------------------------


class PageBody(BaseModel):
    base_version: StrictInt = Field(..., ge=0)
    mode: Literal["own", "together"]
    doc: Dict[str, Any]
    snapshot_asset_id: Optional[uuid.UUID] = None
    # The saving phone could not render a new snapshot (design 2.2).
    snapshot_stale: StrictBool = False


class PresenceBody(BaseModel):
    editing: StrictBool


class AssetBody(BaseModel):
    asset_id: uuid.UUID
    page_id: Optional[uuid.UUID] = None
    kind: Any = None
    content_type: Any = None
    byte_size: StrictInt = Field(..., gt=0)
    sha256: str


class UrlsBody(BaseModel):
    asset_ids: List[uuid.UUID] = Field(..., max_length=MAX_URLS)


def _no_constant(name: str) -> Any:
    raise ValueError(name)


async def _page_body(request: Request) -> PageBody:
    """Route 13's body, read with a cap before it is parsed: 413
    doc_too_large past BODY_MAX_BYTES."""
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > BODY_MAX_BYTES:
        raise _doc_too_large()
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > BODY_MAX_BYTES:
            raise _doc_too_large()
    try:
        data = json.loads(bytes(raw), parse_constant=_no_constant)
    except (ValueError, RecursionError):
        raise ShareError(422, "invalid_request", "body: json_invalid") from None
    try:
        return PageBody.model_validate(data)
    except ValidationError as exc:
        raise _invalid_request(exc) from None


# --- Helpers ------------------------------------------------------------------------


async def _member_role(conn: AsyncConnection, collection_id: uuid.UUID, user_id: uuid.UUID, action: str) -> str:
    """For reads: no lock. 404 for an unknown collection, then the rights check."""
    found = (
        await conn.execute(select(collections.c.id).where(collections.c.id == collection_id))
    ).scalar_one_or_none()
    if found is None:
        raise sharing._not_found()
    role = await sharing._role(conn, collection_id, user_id)
    sharing._check(role, action)
    return role  # type: ignore[return-value]


def _check_can_edit(role: str, page: Any, user_id: uuid.UUID) -> None:
    """An own page: only its author, while they may edit their own pages.
    A page made together: anyone who may edit those (design 3)."""
    if page.mode == "own":
        allowed = page.author_id == user_id and EDIT_OWN_PAGES in RIGHTS[role]
    else:
        allowed = EDIT_TOGETHER_PAGES in RIGHTS[role]
    if not allowed:
        raise ShareError(403, "forbidden_role", "Your role in this collection does not allow this.")


async def _page(conn: AsyncConnection, collection_id: uuid.UUID, page_id: uuid.UUID) -> Any:
    return (
        await conn.execute(select(pages).where(pages.c.id == page_id, pages.c.collection_id == collection_id))
    ).one_or_none()


def _write_limit(request: Request, user_id: uuid.UUID) -> None:
    sharing._limit(request.app.state.share_limits.writes, str(user_id))


async def _claim_files(
    conn: AsyncConnection,
    request: Request,
    collection_id: uuid.UUID,
    page_id: uuid.UUID,
    refs: Set[uuid.UUID],
    snapshot: Optional[uuid.UUID],
) -> None:
    """Design 6.2 steps 3-4: every file the page names is a file of this
    collection, not another page's; a pending one is HEADed in R2 and must
    have its registered size. Then they are all ready, this page's, and
    referenced."""
    if not refs:
        return
    rows = {
        row.id: row
        for row in (
            await conn.execute(select(assets).where(assets.c.id.in_(refs)).with_for_update())
        ).all()
    }
    for ref in sorted(refs):
        row = rows.get(ref)
        if row is None or row.collection_id != collection_id:
            raise _asset_missing("File {} is not in this collection.".format(ref))
        if row.page_id is not None and row.page_id != page_id:
            raise _asset_missing("File {} belongs to another page.".format(ref))
    if snapshot is not None and rows[snapshot].kind != "snapshot":
        raise _asset_missing("File {} is not a snapshot.".format(snapshot))
    pending = [rows[ref] for ref in sorted(refs) if rows[ref].state == "pending"]
    if pending:
        store = request.app.state.storage
        if store is None:
            raise _storage_unavailable()
        try:
            sizes = await asyncio.gather(*(store.head(storage.object_key(collection_id, row.id)) for row in pending))
        except storage.StorageError as exc:
            log.warning("shared file check failed", extra={"collection_id": str(collection_id), "error": str(exc)})
            raise _storage_unavailable() from None
        for row, size in zip(pending, sizes):
            if size is None:
                raise _asset_missing("File {} has not been uploaded.".format(row.id))
            if size != row.byte_size:
                raise _asset_missing("File {} does not have the size it was registered with.".format(row.id))
    await conn.execute(
        update(assets).where(assets.c.id.in_(refs)).values(state="ready", page_id=page_id, unreferenced_since=None)
    )


# --- 13: save a page ------------------------------------------------------------------


@router.put("/shared/collections/{collection_id}/pages/{page_id}")
async def put_page(
    collection_id: uuid.UUID, page_id: uuid.UUID, request: Request, user_id: uuid.UUID = Depends(writer)
):
    """Creates the page (base_version 0, 201) or saves a new version (200),
    in one transaction (design 6.2):

    1. lock the collection, check the caller's role;
    2. compare base_version: 409 version_conflict with current_version;
    3. check the doc (4.2) and its authors;
    4. HEAD each referenced file still pending, check its size, mark it ready;
    5. mark the page's files it no longer names (unreferenced_since), and
       clear the mark on the ones it names again;
    6. write the page (version + 1, title and memory_date from the doc)
       and one change.

    A save with base_version > 0 of a page that does not exist is 404: it
    was deleted."""
    _write_limit(request, user_id)
    body = await _page_body(request)
    doc = check_doc(body.doc)
    refs = set(doc.files)
    if body.snapshot_asset_id is not None:
        refs.add(body.snapshot_asset_id)
    async with request.app.state.engine.begin() as conn:
        _, role = await sharing._locked(conn, collection_id, user_id, VIEW)
        page = (await conn.execute(select(pages).where(pages.c.id == page_id))).one_or_none()
        if page is not None and page.collection_id != collection_id:
            raise sharing._not_found()
        if page is None:
            sharing._check(role, ADD_PAGE)
            if body.base_version != 0:
                raise sharing._not_found()
            count = (
                await conn.execute(
                    select(func.count()).select_from(pages).where(pages.c.collection_id == collection_id)
                )
            ).scalar_one()
            if count >= MAX_PAGES:
                raise ShareError(409, "page_limit", "This collection has as many pages as allowed.")
            author, before = user_id, None
        else:
            _check_can_edit(role, page, user_id)
            if body.base_version != page.version:
                raise ShareError(
                    409,
                    "version_conflict",
                    "This page has changed since that version.",
                    extra={"current_version": page.version},
                )
            if body.mode != page.mode:
                raise ShareError(409, "mode_mismatch", "A page keeps the mode it was first saved with.")
            author, before = page.author_id, _stored_authors(page.doc)
        check_authors(doc, body.mode, author, user_id, before)
        await _claim_files(conn, request, collection_id, page_id, refs, body.snapshot_asset_id)
        await conn.execute(
            update(assets)
            .where(
                assets.c.collection_id == collection_id,
                assets.c.page_id == page_id,
                assets.c.state == "ready",
                assets.c.unreferenced_since.is_(None),
                assets.c.id.not_in(refs),
            )
            .values(unreferenced_since=func.now())
        )
        values = {
            "title": doc.title,
            "memory_date": doc.memory_date,
            "doc": body.doc,
            "snapshot_asset_id": body.snapshot_asset_id,
            "snapshot_stale": body.snapshot_stale,
            "updated_by": user_id,
        }
        if page is None:
            await conn.execute(
                insert(pages).values(id=page_id, collection_id=collection_id, author_id=user_id, mode=body.mode,
                                     version=1, **values)
            )
            version = 1
        else:
            version = (
                await conn.execute(
                    update(pages)
                    .where(pages.c.id == page_id)
                    .values(version=pages.c.version + 1, updated_at=func.now(), **values)
                    .returning(pages.c.version)
                )
            ).scalar_one()
        seq = await sharing._log_changes(conn, collection_id, ("page", page_id))
    log.info(
        "shared page saved",
        extra={"collection_id": str(collection_id), "page_id": str(page_id), "user_id": str(user_id),
               "version": version},
    )
    return JSONResponse({"version": version, "seq": seq}, status_code=201 if page is None else 200)


# --- 14, 15: read and delete a page ---------------------------------------------------------


@router.get("/shared/collections/{collection_id}/pages/{page_id}")
async def get_page(
    collection_id: uuid.UUID, page_id: uuid.UUID, request: Request, user_id: uuid.UUID = Depends(current_user)
):
    """Any member. `seq` is the change number that last wrote the page."""
    changes = sharing.changes
    last = (
        select(func.max(changes.c.seq))
        .where(changes.c.collection_id == collection_id, changes.c.kind == "page", changes.c.ref_id == page_id)
        .scalar_subquery()
    )
    async with request.app.state.engine.begin() as conn:
        await _member_role(conn, collection_id, user_id, VIEW)
        page = (
            await conn.execute(
                select(pages, last.label("seq")).where(pages.c.id == page_id, pages.c.collection_id == collection_id)
            )
        ).one_or_none()
    if page is None:
        raise sharing._not_found()
    return page_answer(page, page.seq or 0)


def page_answer(page: Any, seq: int) -> Dict[str, Any]:
    """A page as route 14 and sync (api #176) answer it; `seq` is the
    change number that last wrote it."""
    return {
        "id": str(page.id),
        "seq": seq,
        "deleted": False,
        "mode": page.mode,
        "author_id": str(page.author_id),
        "version": page.version,
        "doc": page.doc,
        "snapshot_asset_id": str(page.snapshot_asset_id) if page.snapshot_asset_id else None,
        "snapshot_stale": page.snapshot_stale,
        "title": page.title,
        "memory_date": sharing._iso(page.memory_date),
        "created_at": sharing._iso(page.created_at),
        "updated_at": sharing._iso(page.updated_at),
        "updated_by": str(page.updated_by) if page.updated_by else None,
    }


@router.delete("/shared/collections/{collection_id}/pages/{page_id}", status_code=204)
async def delete_page(
    collection_id: uuid.UUID, page_id: uuid.UUID, request: Request, user_id: uuid.UUID = Depends(current_user)
):
    """Its author (an own page) or creator (a page made together), while
    they may edit their own pages, or the owner (design 1.7). Queues the R2
    key of every file of the page (its page_id) and deletes their rows,
    then the page; the hourly pass deletes the objects."""
    _write_limit(request, user_id)
    async with request.app.state.engine.begin() as conn:
        _, role = await sharing._locked(conn, collection_id, user_id, VIEW)
        page = await _page(conn, collection_id, page_id)
        if page is None:
            raise sharing._not_found()
        mine = page.author_id == user_id and EDIT_OWN_PAGES in RIGHTS[role]
        if not (mine or DELETE_ANY_PAGE in RIGHTS[role]):
            raise ShareError(403, "forbidden_role", "Your role in this collection does not allow this.")
        queued, _ = await remove_page(conn, collection_id, page_id)
    log.info(
        "shared page deleted",
        extra={"collection_id": str(collection_id), "page_id": str(page_id), "user_id": str(user_id),
               "files_queued": queued},
    )
    return Response(status_code=204)


async def remove_page(conn: AsyncConnection, collection_id: uuid.UUID, page_id: uuid.UUID) -> Tuple[int, int]:
    """Route 15's delete, under the collection lock the caller holds (also
    `sharing_admin remove-page`, api #178): queues the R2 key of every file
    of the page (its page_id) and deletes their rows, deletes the page,
    clears the cover if it was this page, and logs the changes. Returns
    the keys newly queued and the collection's last change number."""
    queued = (
        await conn.execute(
            text(
                "INSERT INTO shared_asset_deletions (r2_key) "
                "SELECT 'c/' || collection_id::text || '/' || id::text FROM shared_assets "
                "WHERE collection_id = :c AND page_id = :p ON CONFLICT (r2_key) DO NOTHING"
            ),
            {"c": collection_id, "p": page_id},
        )
    ).rowcount
    await conn.execute(delete(assets).where(assets.c.collection_id == collection_id, assets.c.page_id == page_id))
    await conn.execute(delete(pages).where(pages.c.id == page_id))
    refs = [("page", page_id)]
    cover = (
        await conn.execute(
            update(collections)
            .where(collections.c.id == collection_id, collections.c.cover_page_id == page_id)
            .values(cover_page_id=None, updated_at=func.now())
            .returning(collections.c.id)
        )
    ).scalar_one_or_none()
    if cover is not None:
        refs.append(("collection", collection_id))
    seq = await sharing._log_changes(conn, collection_id, *refs)
    return queued, seq


# --- 16: presence ------------------------------------------------------------------------


@router.put("/shared/collections/{collection_id}/pages/{page_id}/presence", status_code=204)
async def put_presence(
    collection_id: uuid.UUID,
    page_id: uuid.UUID,
    body: PresenceBody,
    request: Request,
    user_id: uuid.UUID = Depends(writer),
):
    """`editing: true` (anyone who may edit the page) holds the caller's
    row for 45 s; the phone repeats it every 20 s. `false` (any member)
    deletes it. Sync (api #176) reports the rows."""
    _write_limit(request, user_id)
    async with request.app.state.engine.begin() as conn:
        _, role = await sharing._locked(conn, collection_id, user_id, VIEW)
        page = await _page(conn, collection_id, page_id)
        if page is None:
            raise sharing._not_found()
        if body.editing:
            _check_can_edit(role, page, user_id)
            until = sharing._now() + PRESENCE_TTL
            await conn.execute(
                pg_insert(presence)
                .values(page_id=page_id, user_id=user_id, until=until)
                .on_conflict_do_update(index_elements=[presence.c.page_id, presence.c.user_id], set_={"until": until})
            )
        else:
            await conn.execute(delete(presence).where(presence.c.page_id == page_id, presence.c.user_id == user_id))
    return Response(status_code=204)


# --- 17, 18: files ----------------------------------------------------------------------


@router.post("/shared/collections/{collection_id}/assets")
async def register_asset(
    collection_id: uuid.UUID, body: AssetBody, request: Request, user_id: uuid.UUID = Depends(writer)
):
    """Owner or editor. Registers a file and answers 201 with a 15 min
    presigned PUT (content type and length signed), or 200 {"ready": true}
    when the file is already in R2 and checked. Registering a pending file
    again (the uploader only) updates it and gives a new URL. 429
    quota_exceeded when the caller's files, pending ones included, would
    pass 1 GB. Not in the write limit: a page with 20 files is one write,
    and registrations are bounded by the file sizes and the quota."""
    content_type = body.content_type.strip().lower() if isinstance(body.content_type, str) else None
    if not isinstance(body.kind, str) or body.kind not in KINDS or content_type not in KINDS[body.kind][0]:
        raise ShareError(
            422, "unsupported_type",
            "Allowed: photos, stickers and backdrops as image/jpeg or image/png, audio as audio/mp4, "
            "snapshots as image/jpeg.",
        )
    if not SHA256_HEX.fullmatch(body.sha256):
        raise ShareError(422, "invalid_request", "body.sha256: not_hex_sha256")
    limit = KINDS[body.kind][1]
    if body.byte_size > limit:
        raise ShareError(413, "too_large", "A {} is at most {} MB.".format(body.kind, limit // MB))
    store = request.app.state.storage
    if store is None:
        raise _storage_unavailable()
    asset_id = body.asset_id
    key = storage.object_key(collection_id, asset_id)
    conflict = ShareError(409, "asset_conflict", "That file id is already used; make a new one.")
    async with request.app.state.engine.begin() as conn:
        await sharing._locked(conn, collection_id, user_id, ADD_PAGE)
        existing = (
            await conn.execute(select(assets).where(assets.c.id == asset_id).with_for_update())
        ).one_or_none()
        if existing is not None:
            if existing.collection_id != collection_id:
                raise conflict
            if existing.state == "ready":
                return {"ready": True}
            if existing.uploader_id != user_id:
                raise conflict
        # The quota counts across collections: the user's lock orders this
        # user's registrations (collection, then user: sharing.py's order).
        await sharing._lock_user(conn, user_id)
        used = (
            await conn.execute(
                select(func.coalesce(func.sum(assets.c.byte_size), 0)).where(
                    assets.c.uploader_id == user_id, assets.c.id != asset_id
                )
            )
        ).scalar_one()
        if used + body.byte_size > QUOTA_BYTES:
            raise ShareError(
                429, "quota_exceeded", "Your shared files would pass your storage limit.",
                extra={"used": int(used), "limit": QUOTA_BYTES},
            )
        values = {
            "page_id": body.page_id,
            "kind": body.kind,
            "content_type": content_type,
            "byte_size": body.byte_size,
            "sha256": body.sha256.lower(),
        }
        if existing is not None:
            # A new 24 h for a registration made again (purge.py).
            await conn.execute(update(assets).where(assets.c.id == asset_id).values(created_at=func.now(), **values))
        else:
            made = (
                await conn.execute(
                    pg_insert(assets)
                    .values(id=asset_id, collection_id=collection_id, uploader_id=user_id, **values)
                    .on_conflict_do_nothing(index_elements=[assets.c.id])
                    .returning(assets.c.id)
                )
            ).scalar_one_or_none()
            if made is None:
                raise conflict
        # A key queued by an earlier registration of this id must not
        # delete the new upload (the hourly pass locks the rows it deletes).
        await conn.execute(text("DELETE FROM shared_asset_deletions WHERE r2_key = :k"), {"k": key})
    url, headers = store.presign_put(key, content_type, body.byte_size)
    log.info(
        "shared file registered",
        extra={"collection_id": str(collection_id), "asset_id": str(asset_id), "user_id": str(user_id),
               "kind": body.kind, "byte_size": body.byte_size},
    )
    expires_at = sharing._now() + storage.PUT_TTL
    return JSONResponse(
        {"upload": {"url": url, "method": "PUT", "headers": headers, "expires_at": sharing._iso(expires_at)}},
        status_code=201,
    )


@router.post("/shared/collections/{collection_id}/assets/urls")
async def asset_urls(
    collection_id: uuid.UUID, body: UrlsBody, request: Request, user_id: uuid.UUID = Depends(current_user)
):
    """Any member: 1 h presigned GETs for up to 100 files. An id that is not
    ready, or not in this collection, is left out (not an error)."""
    store = request.app.state.storage
    if store is None:
        raise _storage_unavailable()
    async with request.app.state.engine.begin() as conn:
        await _member_role(conn, collection_id, user_id, VIEW)
        ready = (
            await conn.execute(
                select(assets.c.id).where(
                    assets.c.collection_id == collection_id,
                    assets.c.state == "ready",
                    assets.c.id.in_(set(body.asset_ids)),
                )
            )
        ).scalars().all()
    expires_at = sharing._now() + storage.GET_TTL
    urls = {str(asset_id): store.presign_get(storage.object_key(collection_id, asset_id)) for asset_id in ready}
    return {"urls": urls, "expires_at": sharing._iso(expires_at)}
