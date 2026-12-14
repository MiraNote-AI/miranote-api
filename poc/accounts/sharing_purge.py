"""What leaves the server with a person (collaboration v0, api #177): the
collaboration design (MiraNote-AI/.github#40) sections 1.7 and 9.1-9.2,
decided as Q3 A (what someone added leaves with them) and Q4 A (ownership
passes to the editor who joined first; with no editor the collection is
deleted).

- purge_user(conn, user_id, collection_id=None) takes a person's content
  out of one collection, or out of every collection they are in or wrote
  to. Leave and remove (sharing.py route 7) call it for that collection,
  after the membership change.
- purge_account(conn, user_id) is what purge.py runs before it deletes a
  marked account's users row, in that account's transaction: purge_user
  for every collection, ownership passed on or the collection deleted,
  the links they made revoked, then their profile, memberships, presence
  and blocks deleted and their ids taken out of reports. Afterwards no
  row refers to the account through the three keys without a cascade
  (shared_collections.owner_id, shared_pages.author_id,
  shared_assets.uploader_id), so the users row can go.

What purge_user does in one collection:

1. their own pages are deleted, with their files;
2. on pages made together, their elements are removed. A page they
   created that still holds someone else's elements passes to the earliest
   such author (the one who joined the collection first); one left without
   elements is deleted. A page that is changed gets a new version, and its
   snapshot is dropped (snapshot_stale), so no image of their elements
   survives in a preview;
3. every file they uploaded to the collection leaves too (design 4.3:
   uploader_id is what the purge goes by), as do the files of their removed
   elements and the dropped snapshots. Where a page that stays still names
   such a file (another member's element, the backdrop), the name is
   blanked, so the page still saves;
4. their presence is deleted, and their id is taken out of updated_by;
5. one change per page changed or deleted, plus a collection change when
   the cover page was deleted (sharing._log_changes).

Files are never deleted here: their R2 keys go into shared_asset_deletions
and their rows are deleted, as a page or collection delete does; the
hourly pass deletes them in R2 (purge.py).

Every step runs in the caller's transaction, and each collection is locked
first with sharing._lock_collection, the lock every collection write
takes. purge_account locks its collections in id order and before the
users row, the order the routes keep (collection, then user).
"""

from __future__ import annotations

import copy
import uuid
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from sqlalchemy import and_, delete, func, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncConnection

from models import User
from sharing_models import (
    SharedAsset,
    SharedBlock,
    SharedCollection,
    SharedLink,
    SharedMember,
    SharedPage,
    SharedPresence,
    SharedProfile,
    SharedReport,
)

# sharing and sharing_pages (the lock, the change feed and the doc rules)
# are imported where they are used: sharing imports auth, auth imports
# purge, and purge imports this module.

users = User.__table__
collections = SharedCollection.__table__
members = SharedMember.__table__
links = SharedLink.__table__
pages = SharedPage.__table__
assets = SharedAsset.__table__
presence = SharedPresence.__table__
profiles = SharedProfile.__table__
blocks = SharedBlock.__table__
reports = SharedReport.__table__

# What one purge did, as purge.py prints it.
COUNTS = (
    "shared_pages_deleted",  # their own pages, and pages made together left without elements
    "shared_pages_changed",  # pages made together that lost elements or files, or passed on
    "shared_pages_passed",  # of those, pages they created, passed to another author
    "shared_collections_passed",  # owned collections passed to the editor who joined first
    "shared_collections_deleted",  # owned collections with no editor left
    "shared_links_revoked",
    "shared_files_queued",  # R2 keys added to shared_asset_deletions
)


def new_counts() -> Dict[str, int]:
    return dict.fromkeys(COUNTS, 0)


def _add(counts: Dict[str, int], more: Dict[str, int]) -> None:
    for name, value in more.items():
        counts[name] += value


# A page made together that names this user in doc.authors. The phone writes
# upper-case ids, so the match ignores case; a doc without an authors object
# names no one.
_NAMES_USER = (
    "EXISTS (SELECT 1 FROM jsonb_each_text(CASE WHEN jsonb_typeof(shared_pages.doc -> 'authors') = 'object' "
    "THEN shared_pages.doc -> 'authors' END) AS a WHERE lower(a.value) = :mine)"
)

# Deletes file rows and queues their R2 keys (c/<collection_id>/<asset_id>,
# design 4.1), as routes 4 and 15 do; returns the keys newly queued.
_QUEUE = (
    "WITH gone AS (DELETE FROM shared_assets WHERE collection_id = :c AND {} RETURNING collection_id, id) "
    "INSERT INTO shared_asset_deletions (r2_key) "
    "SELECT 'c/' || collection_id::text || '/' || id::text FROM gone ON CONFLICT (r2_key) DO NOTHING"
)


async def _queue(conn: AsyncConnection, collection_id: uuid.UUID, where: str, **params: Any) -> int:
    return (await conn.execute(text(_QUEUE.format(where)), dict(params, c=collection_id))).rowcount


async def collections_of(conn: AsyncConnection, user_id: uuid.UUID) -> List[uuid.UUID]:
    """Every collection the user is in (any role, removed too), owns, wrote
    a page or element in, uploaded a file to or made a live link for, in id
    order: the order they are locked in."""
    rows = await conn.execute(
        text(
            "SELECT collection_id FROM shared_members WHERE user_id = :u "
            "UNION SELECT id FROM shared_collections WHERE owner_id = :u "
            "UNION SELECT collection_id FROM shared_pages WHERE author_id = :u "
            "UNION SELECT collection_id FROM shared_assets WHERE uploader_id = :u "
            "UNION SELECT collection_id FROM shared_links WHERE created_by = :u AND revoked_at IS NULL "
            "UNION SELECT collection_id FROM shared_pages WHERE mode = 'together' AND " + _NAMES_USER + " "
            "ORDER BY 1"
        ),
        {"u": user_id, "mine": str(user_id)},
    )
    return [row[0] for row in rows]


# --- The page doc (design 4.2; checked on save by sharing_pages.check_doc) ------


def _items(doc: Any) -> List[Any]:
    memory = doc.get("memory") if isinstance(doc, dict) else None
    items = memory.get("items") if isinstance(memory, dict) else None
    return items if isinstance(items, list) else []


def _authors(doc: Any) -> Dict[uuid.UUID, uuid.UUID]:
    import sharing_pages

    raw = doc.get("authors") if isinstance(doc, dict) else None
    authors: Dict[uuid.UUID, uuid.UUID] = {}
    for key, value in (raw.items() if isinstance(raw, dict) else ()):
        element, author = sharing_pages._uuid(key), sharing_pages._uuid(value)
        if element is not None and author is not None:
            authors[element] = author
    return authors


def _element_id(item: Any) -> Optional[uuid.UUID]:
    import sharing_pages

    return sharing_pages._uuid(item.get("id")) if isinstance(item, dict) else None


def _file_slots(doc: Any, items: Iterable[Any]) -> List[Tuple[Dict[str, Any], str]]:
    """(object, key) of each file name in these elements, and the backdrop."""
    import sharing_pages

    slots = []
    for item in items:
        content = item.get("content") if isinstance(item, dict) else None
        kind = content.get("kind") if isinstance(content, dict) else None
        payload = content.get(kind) if isinstance(kind, str) and kind in sharing_pages.ELEMENT_FILES else None
        if isinstance(payload, dict):
            slots.append((payload, "fileName"))
    memory = doc.get("memory") if isinstance(doc, dict) else None
    if isinstance(memory, dict):
        slots.append((memory, "backgroundFileName"))
    return slots


def _file_id(name: Any) -> Optional[uuid.UUID]:
    import sharing_pages

    match = sharing_pages.FILE_NAME.fullmatch(name) if isinstance(name, str) else None
    return uuid.UUID(match.group(1)) if match else None


def _named(slots: Iterable[Tuple[Dict[str, Any], str]]) -> Set[uuid.UUID]:
    return {f for f in (_file_id(obj.get(key)) for obj, key in slots) if f is not None}


# --- One collection -------------------------------------------------------------


ACTIVE_ROLES = ("owner", "editor", "viewer")


async def _earliest(
    conn: AsyncConnection, collection_id: uuid.UUID, roles: Iterable[str], among: Optional[Iterable[uuid.UUID]] = None
) -> Optional[uuid.UUID]:
    """The member in one of these roles (and among these users, if given)
    who joined the collection first, then the lower id, leaving out
    accounts that are being deleted; None when there is none."""
    query = (
        select(members.c.user_id)
        .select_from(members.join(users, users.c.id == members.c.user_id))
        .where(
            members.c.collection_id == collection_id,
            members.c.role.in_(tuple(roles)),
            users.c.deletion_requested_at.is_(None),
        )
        .order_by(members.c.joined_at, members.c.user_id)
        .limit(1)
    )
    if among is not None:
        among = list(among)
        if not among:
            return None
        query = query.where(members.c.user_id.in_(among))
    return (await conn.execute(query)).scalar_one_or_none()


async def _purge_collection(conn: AsyncConnection, user_id: uuid.UUID, collection_id: uuid.UUID) -> Dict[str, int]:
    """purge_user's work in one collection, whose lock the caller holds."""
    import sharing

    counts = new_counts()
    uploads = set(
        (
            await conn.execute(
                select(assets.c.id).where(assets.c.collection_id == collection_id, assets.c.uploader_id == user_id)
            )
        ).scalars()
    )
    # Their pages, pages made together that name them as an author, and any
    # page one of their files belongs to (a save gives every file it names
    # that page's id).
    rows = (
        await conn.execute(
            select(pages.c.id, pages.c.author_id, pages.c.mode, pages.c.doc, pages.c.snapshot_asset_id)
            .where(
                pages.c.collection_id == collection_id,
                or_(
                    pages.c.author_id == user_id,
                    and_(pages.c.mode == "together", text(_NAMES_USER).bindparams(mine=str(user_id))),
                    pages.c.id.in_(
                        select(assets.c.page_id).where(
                            assets.c.collection_id == collection_id, assets.c.uploader_id == user_id
                        )
                    ),
                ),
            )
            .order_by(pages.c.id)
        )
    ).all()

    deleted: List[uuid.UUID] = []
    leaving: Set[uuid.UUID] = set(uploads)  # files whose keys are queued
    refs: List[Tuple[str, uuid.UUID]] = []
    for page in rows:
        if page.mode == "own" and page.author_id == user_id:
            deleted.append(page.id)
            continue
        doc = copy.deepcopy(page.doc)
        authors = _authors(doc)
        kept, removed = [], []
        for item in _items(doc):
            element = _element_id(item)
            # An element without an authors entry is the page author's (an
            # own page's are all theirs); a save always names every element.
            author = authors.get(element, page.author_id) if element is not None else page.author_id
            (removed if author == user_id else kept).append(item)
        others = {authors.get(_element_id(item), page.author_id) for item in kept}
        if page.author_id == user_id:
            heir = await _earliest(conn, collection_id, ACTIVE_ROLES, among=set(others) - {user_id})
            if heir is None:  # no one else's element left in a page they created
                deleted.append(page.id)
                continue
        else:
            heir = page.author_id
            if removed and not kept:  # left without elements
                deleted.append(page.id)
                continue
        # The files of their elements that no kept element names, and their
        # own files wherever they are named; the snapshot is dropped below.
        kept_slots = _file_slots(doc, kept)
        gone = (_named(_file_slots({}, removed)) - _named(kept_slots)) | uploads
        blanked = [(obj, key) for obj, key in kept_slots if _file_id(obj.get(key)) in gone]
        if not removed and not blanked and heir == page.author_id and page.snapshot_asset_id not in uploads:
            continue  # only an unused file of theirs pointed here; the page is as it was
        for obj, key in blanked:
            obj[key] = ""
        if removed:
            doc["memory"]["items"] = kept
            gone_ids = {str(_element_id(item)).lower() for item in removed}
            if isinstance(doc.get("authors"), dict):
                doc["authors"] = {k: v for k, v in doc["authors"].items() if str(k).lower() not in gone_ids}
        leaving |= gone
        if page.snapshot_asset_id is not None:
            leaving.add(page.snapshot_asset_id)
        await conn.execute(
            update(pages)
            .where(pages.c.id == page.id)
            .values(
                doc=doc,
                author_id=heir,
                version=pages.c.version + 1,
                snapshot_asset_id=None,
                snapshot_stale=True,
                updated_at=func.now(),
                updated_by=None,
            )
        )
        counts["shared_pages_changed"] += 1
        counts["shared_pages_passed"] += int(heir != page.author_id)
        refs.append(("page", page.id))

    if deleted:
        # As route 15: the files of each page (its page_id), then the page;
        # presence cascades.
        counts["shared_files_queued"] += await _queue(conn, collection_id, "page_id = ANY(:p)", p=deleted)
        await conn.execute(delete(pages).where(pages.c.id.in_(deleted)))
        counts["shared_pages_deleted"] += len(deleted)
        refs.extend(("page", page_id) for page_id in deleted)
        cover = (
            await conn.execute(
                update(collections)
                .where(collections.c.id == collection_id, collections.c.cover_page_id.in_(deleted))
                .values(cover_page_id=None, updated_at=func.now())
                .returning(collections.c.id)
            )
        ).scalar_one_or_none()
        if cover is not None:
            refs.append(("collection", collection_id))
    if leaving:
        counts["shared_files_queued"] += await _queue(conn, collection_id, "id = ANY(:a)", a=list(leaving))
    in_collection = select(pages.c.id).where(pages.c.collection_id == collection_id)
    await conn.execute(delete(presence).where(presence.c.user_id == user_id, presence.c.page_id.in_(in_collection)))
    await conn.execute(
        update(pages)
        .where(pages.c.collection_id == collection_id, pages.c.updated_by == user_id)
        .values(updated_by=None)
    )
    if refs:
        await sharing._log_changes(conn, collection_id, *refs)
    return counts


async def purge_user(
    conn: AsyncConnection, user_id: uuid.UUID, collection_id: Optional[uuid.UUID] = None
) -> Dict[str, int]:
    """Takes the user's content out of one collection, or out of every
    collection they are in or wrote to (collections_of). Their membership
    is the caller's to change. Safe to run again: a second run finds
    nothing to do."""
    import sharing

    counts = new_counts()
    for one in [collection_id] if collection_id is not None else await collections_of(conn, user_id):
        if await sharing._lock_collection(conn, one) is not None:
            _add(counts, await _purge_collection(conn, user_id, one))
    return counts


async def purge_account(conn: AsyncConnection, user_id: uuid.UUID) -> Dict[str, int]:
    """Everything shared the account holds, before purge.py deletes its
    users row in the same transaction (design 9.1). Per collection, under
    its lock and in id order: a collection they own with no editor left is
    deleted, viewers or not (Q4 A), with its files queued as route 4 does.
    Otherwise purge_user runs, ownership passes to the editor who joined
    first (the change feed gets the collection and the new owner), the
    links they made are revoked, and their membership is deleted. Then
    their profile, any membership, presence and blocks (both ways) go, and
    reports keep their rows with the user's ids set to null."""
    import sharing

    counts = new_counts()
    for collection_id in await collections_of(conn, user_id):
        collection = await sharing._lock_collection(conn, collection_id)
        if collection is None:
            continue
        owned = collection.owner_id == user_id
        heir = await _earliest(conn, collection_id, ("editor",)) if owned else None
        if owned and heir is None:
            counts["shared_files_queued"] += await _queue(conn, collection_id, "true")
            await conn.execute(delete(collections).where(collections.c.id == collection_id))
            counts["shared_collections_deleted"] += 1
            continue
        _add(counts, await _purge_collection(conn, user_id, collection_id))
        refs: List[Tuple[str, uuid.UUID]] = []
        if owned:
            await conn.execute(
                update(collections)
                .where(collections.c.id == collection_id)
                .values(owner_id=heir, updated_at=func.now())
            )
            await conn.execute(
                update(members)
                .where(members.c.collection_id == collection_id, members.c.user_id == heir)
                .values(role="owner")
            )
            refs += [("collection", collection_id), ("member", heir)]
            counts["shared_collections_passed"] += 1
        counts["shared_links_revoked"] += (
            await conn.execute(
                update(links)
                .where(links.c.collection_id == collection_id, links.c.created_by == user_id,
                       links.c.revoked_at.is_(None))
                .values(revoked_at=func.now())
            )
        ).rowcount
        left = (
            await conn.execute(
                delete(members)
                .where(members.c.collection_id == collection_id, members.c.user_id == user_id)
                .returning(members.c.user_id)
            )
        ).first()
        if left is not None:
            refs.append(("member", user_id))
        if refs:
            await sharing._log_changes(conn, collection_id, *refs)

    # The rest would cascade or be set to null with the users row; done here
    # so the account's shared rows go in one place (design 9.1 steps 4-5).
    await conn.execute(delete(profiles).where(profiles.c.user_id == user_id))
    await conn.execute(delete(members).where(members.c.user_id == user_id))
    await conn.execute(delete(presence).where(presence.c.user_id == user_id))
    await conn.execute(delete(blocks).where((blocks.c.blocker_id == user_id) | (blocks.c.blocked_id == user_id)))
    await conn.execute(update(reports).where(reports.c.reporter_id == user_id).values(reporter_id=None))
    await conn.execute(update(reports).where(reports.c.reported_user_id == user_id).values(reported_user_id=None))
    return counts
