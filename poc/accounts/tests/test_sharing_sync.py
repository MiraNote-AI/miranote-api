"""The sync feed (collaboration v0, api #176; design 5.1, 5.3, 2.3, 6.2
route 5, 6.5), against a real Postgres.

The shapes are the ones the phone reads (ios #324 and #325, the comments
on api #176). `Phone` below applies an answer the way the phone's
SharingEngine+Sync.swift does (without its outbox), so the tests check
what a phone ends up with, not only what the server sends.
sharing_sync and purge's new function are used only inside tests, so on a
branch without them each test fails on its own."""

from __future__ import annotations

import asyncio
import copy
import datetime as dt
import json
import random
import re
import threading
import uuid

import pytest
from sqlalchemy.pool import NullPool

import db
import main
import purge
import sharing
from tests.conftest import TEST_URL, run_sql
from tests.test_sharing import (  # noqa: F401 -- client is a fixture
    Clock,
    add_link_row,
    auth,
    client,
    create,
    feed,
    path,
    reason,
    seq_of,
    set_name,
    token_for,
)
from tests.test_sharing_pages import item, make_doc, save, up
from tests.test_usage import new_user

SERVER_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")
ACTIVE = ("owner", "editor", "viewer")
OLD = "now() - interval '31 days'"


# --- helpers ----------------------------------------------------------------------


def post_sync(client, user, cursors=None):
    return client.post(
        "/shared/sync", headers=auth(user), json={"cursors": {str(k): v for k, v in (cursors or {}).items()}}
    )


def sync(client, user, cursors=None):
    r = post_sync(client, user, cursors)
    assert r.status_code == 200, r.text
    return r.json()


def people(members):
    """A member list without joined_at (its own test checks it)."""
    return [{k: v for k, v in m.items() if k != "joined_at"} for m in members]


def one(answer, collection_id):
    found = [c for c in answer["collections"] if c["id"] == str(collection_id)]
    assert len(found) == 1, answer
    return found[0]


def named(client, name):
    user = new_user()
    set_name(client, user, name)
    return user


def join_as(client, user, collection_id, role="editor"):
    token = token_for(add_link_row(collection_id, role))
    r = client.post("/shared/links/{}/join".format(token), headers=auth(user), json={})
    assert r.status_code == 200, r.text


def new_page(client, user, collection_id, items=1):
    page_id = uuid.uuid4()
    r = save(client, user, collection_id, page_id, make_doc(user, [item() for _ in range(items)]))
    assert r.status_code == 201, r.text
    return page_id


def edit(client, user, collection_id, page_id, version, items=2):
    r = save(client, user, collection_id, page_id, make_doc(user, [item() for _ in range(items)]), base=version)
    assert r.status_code == 200, r.text
    return r.json()["version"]


def delete_page(client, user, collection_id, page_id):
    r = client.delete(path(collection_id, "pages", page_id), headers=auth(user))
    assert r.status_code == 204, r.text


def seed_pages(collection_id, author, n):
    """n pages written as route 13 writes them (row, change, seq), in one
    statement; their ids in seq order."""
    rows = run_sql(
        "WITH s AS (UPDATE shared_collections SET seq = seq + :n WHERE id = :c RETURNING seq - :n AS base), "
        "new AS (SELECT gen_random_uuid() AS id, g FROM generate_series(1, :n) g), "
        "p AS (INSERT INTO shared_pages (id, collection_id, author_id, mode, title, memory_date, doc) "
        "      SELECT id, :c, :u, 'own', 'Page ' || g, now(), CAST(:doc AS jsonb) FROM new RETURNING id), "
        "ch AS (INSERT INTO shared_changes (collection_id, seq, kind, ref_id) "
        "       SELECT :c, s.base + new.g, 'page', new.id FROM s, new RETURNING seq, ref_id) "
        "SELECT ref_id FROM ch ORDER BY seq",
        n=n, c=collection_id, u=author, doc=json.dumps(make_doc(author)),
    )
    return [str(row[0]) for row in rows]


def age_feed(collection_id=None, upto=None):
    """Makes feed rows 31 days old (all of them, or one collection's up to a seq)."""
    where = ["true"]
    if collection_id is not None:
        where.append("collection_id = :c")
    if upto is not None:
        where.append("seq <= :s")
    run_sql("UPDATE shared_changes SET at = {} WHERE {}".format(OLD, " AND ".join(where)), c=collection_id, s=upto)


def prune(now=None):
    async def _run():
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            return await purge.prune_shared_feed(engine, now or dt.datetime.now(dt.timezone.utc))
        finally:
            await engine.dispose()

    return asyncio.run(_run())


def no_limits():
    limits = main.app.state.share_limits
    limits.writes = sharing.RateLimiter(10**9, 60)
    limits.calls = sharing.RateLimiter(10**9, 60)


def canon(doc):
    return json.dumps(doc, sort_keys=True)


def truth(user):
    """What the database holds for this user, in Phone.state()'s form."""
    out = {}
    for cid, title, owner, cover, role in run_sql(
        "SELECT c.id, c.title, c.owner_id, c.cover_page_id, m.role FROM shared_members m "
        "JOIN shared_collections c ON c.id = m.collection_id "
        "WHERE m.user_id = :u AND m.role IN ('owner', 'editor', 'viewer')",
        u=user,
    ):
        members = run_sql(
            "SELECT m.user_id, p.display_name, m.role FROM shared_members m "
            "LEFT JOIN shared_profiles p ON p.user_id = m.user_id "
            "WHERE m.collection_id = :c AND m.role IN ('owner', 'editor', 'viewer')",
            c=cid,
        )
        pages = run_sql(
            "SELECT id, version, mode, author_id, snapshot_asset_id, doc::text FROM shared_pages "
            "WHERE collection_id = :c",
            c=cid,
        )
        out[str(cid)] = {
            "title": title,
            "owner_id": str(owner),
            "cover_page_id": str(cover) if cover else None,
            "role": role,
            "members": sorted((str(u), n, r) for u, n, r in members),
            "pages": {
                str(i): (v, m, str(a), str(s) if s else None, canon(json.loads(d)))
                for i, v, m, a, s, d in pages
            },
        }
    return out


def check_answer(answer, cursors, page_limit=200):
    """What every answer must hold, whatever happened before it."""
    assert SERVER_TIME.fullmatch(answer["server_time"]), answer["server_time"]
    for c in answer["collections"]:
        sent = cursors.get(c["id"], 0)
        seqs = [p["seq"] for p in c["pages"]]
        assert seqs == sorted(set(seqs)), seqs  # in seq order, each page once
        assert len({p["id"] for p in c["pages"]}) == len(c["pages"])
        assert len(c["pages"]) <= page_limit
        assert all(s <= c["seq"] for s in seqs)  # a page never runs ahead of its cursor
        if sent <= c["seq"] and not c["resync"]:
            assert all(s > sent for s in seqs)
        if c["has_more"]:  # the last page's seq, or (the answer was full) the cursor sent
            assert c["seq"] == (seqs[-1] if seqs else 0 if c["resync"] and sent > c["seq"] else sent)
        assert (c["page_ids"] is not None) == c["resync"]
        if c["resync"]:
            assert not any(p["deleted"] for p in c["pages"])  # page_ids says what is gone
        if c["members"] is not None:
            assert all(m["role"] in ACTIVE for m in c["members"])
            assert all(SERVER_TIME.fullmatch(m["joined_at"]) for m in c["members"])
            assert all(set(m) == {"user_id", "display_name", "role", "joined_at"} for m in c["members"])
        assert c["role"] in ACTIVE


class Phone:
    """The phone's side of sync: SharingEngine+Sync.swift (ios #325), the
    outbox left out. A pull asks again while a collection has more."""

    def __init__(self, client, user, page_limit=200):
        self.client = client
        self.user = user
        self.page_limit = page_limit
        self.collections = {}
        self.notices = []

    def cursors(self):
        return {cid: c["cursor"] for cid, c in self.collections.items()}

    def pull(self, max_rounds=200):
        for rounds in range(1, max_rounds + 1):
            cursors = self.cursors()
            answer = sync(self.client, self.user, cursors)
            check_answer(answer, cursors, self.page_limit)
            for removal in answer["removed"]:
                self.drop(removal["id"], removal["why"])
            for remote in answer["collections"]:
                self.apply(remote)
            if not any(c["has_more"] for c in answer["collections"]):
                return rounds
        raise AssertionError("the pull did not end")

    def apply(self, remote):
        mine = self.collections.get(remote["id"])
        if mine is None:
            mine = self.collections[remote["id"]] = {"members": remote["members"] or [], "pages": {}}
        elif remote["members"] is not None:
            mine["members"] = remote["members"]
        for key in ("title", "owner_id", "cover_page_id", "role"):
            mine[key] = remote[key]
        for change in sorted(remote["pages"], key=lambda p: p["seq"]):
            old = mine["pages"].get(change["id"])
            if change["deleted"]:
                mine["pages"].pop(change["id"], None)
            elif old is None or change["version"] > old["version"]:
                mine["pages"][change["id"]] = change
        listed = None if remote["has_more"] else [p["id"] for p in remote["pages"] if not p["deleted"]]
        if remote["resync"]:
            kept = remote["page_ids"] if remote["page_ids"] is not None else listed
            if kept is not None:
                for page_id in [p for p in mine["pages"] if p not in set(kept)]:
                    del mine["pages"][page_id]
        mine["cursor"] = remote["seq"]

    def drop(self, collection_id, why):
        if self.collections.pop(collection_id, None) is not None and why != "left":
            self.notices.append((collection_id, why))

    def copy(self):
        """This phone as it is now, to pull later from its own cursors."""
        twin = Phone(self.client, self.user, self.page_limit)
        twin.collections = copy.deepcopy(self.collections)
        return twin

    def state(self):
        return {
            cid: {
                "title": c["title"],
                "owner_id": c["owner_id"],
                "cover_page_id": c["cover_page_id"],
                "role": c["role"],
                "members": sorted((m["user_id"], m["display_name"], m["role"]) for m in c["members"]),
                "pages": {
                    pid: (p["version"], p["mode"], p["author_id"], p["snapshot_asset_id"], canon(p["doc"]))
                    for pid, p in c["pages"].items()
                },
            }
            for cid, c in self.collections.items()
        }


# --- the answer ---------------------------------------------------------------------


def test_a_new_member_gets_the_whole_collection(client):
    ann, sam = named(client, "Ann"), named(client, "Sam")
    collection_id = create(client, ann, "Lisbon, May")
    first = new_page(client, ann, collection_id)
    second = new_page(client, ann, collection_id, items=3)
    join_as(client, sam, collection_id, "editor")

    answer = sync(client, sam)  # no cursor: just joined
    assert set(answer) == {"collections", "removed", "blocked_user_ids", "server_time"}
    assert answer["removed"] == [] and answer["blocked_user_ids"] == []
    assert SERVER_TIME.fullmatch(answer["server_time"])
    c = one(answer, collection_id)
    assert set(c) == {
        "id", "title", "owner_id", "cover_page_id", "role", "seq", "members", "pages", "has_more", "resync",
        "page_ids", "editing",
    }
    assert (c["title"], c["owner_id"], c["cover_page_id"], c["role"]) == ("Lisbon, May", str(ann), None, "editor")
    assert c["seq"] == seq_of(collection_id) == 5  # create (2), two pages, the join
    assert people(c["members"]) == [
        {"user_id": str(ann), "display_name": "Ann", "role": "owner"},
        {"user_id": str(sam), "display_name": "Sam", "role": "editor"},
    ]
    assert (c["has_more"], c["resync"], c["page_ids"], c["editing"]) == (False, False, None, [])
    # Each page as route 14 answers it, with the seq of its change.
    assert [p["id"] for p in c["pages"]] == [str(first), str(second)]
    assert [p["seq"] for p in c["pages"]] == [3, 4]
    for entry in c["pages"]:
        assert entry == client.get(path(collection_id, "pages", entry["id"]), headers=auth(sam)).json()
        assert entry["doc"]["memory"]["items"] and entry["version"] == 1 and entry["deleted"] is False

    # The same answer for a cursor of 0, and for the owner (role owner).
    zero = one(sync(client, sam, {collection_id: 0}), collection_id)
    assert zero == c
    assert one(sync(client, ann), collection_id)["role"] == "owner"


def test_a_cursor_brings_only_what_changed_after_it(client):
    ann, sam = named(client, "Ann"), named(client, "Sam")
    collection_id = create(client, ann)
    join_as(client, sam, collection_id)
    kept = new_page(client, sam, collection_id)
    changed = new_page(client, sam, collection_id)
    gone = new_page(client, sam, collection_id)
    cursor = one(sync(client, ann), collection_id)["seq"]

    nothing = one(sync(client, ann, {collection_id: cursor}), collection_id)
    assert (nothing["seq"], nothing["pages"], nothing["members"]) == (cursor, [], None)

    edit(client, sam, collection_id, changed, 1)
    delete_page(client, ann, collection_id, gone)  # the owner deletes any page
    fresh = new_page(client, ann, collection_id)
    c = one(sync(client, ann, {collection_id: cursor}), collection_id)
    assert c["seq"] == cursor + 3 == seq_of(collection_id)
    assert c["members"] is None  # no member change after the cursor
    assert [(p["id"], p["seq"]) for p in c["pages"]] == [
        (str(changed), cursor + 1), (str(gone), cursor + 2), (str(fresh), cursor + 3),
    ]
    assert c["pages"][0]["version"] == 2
    assert c["pages"][1] == {"id": str(gone), "seq": cursor + 2, "deleted": True}
    assert str(kept) not in [p["id"] for p in c["pages"]]
    # Two saves after the cursor: the page comes once, at its last change.
    v = edit(client, sam, collection_id, kept, 1)
    edit(client, sam, collection_id, kept, v)
    again = one(sync(client, ann, {collection_id: c["seq"]}), collection_id)
    assert [(p["id"], p["seq"], p["version"]) for p in again["pages"]] == [(str(kept), c["seq"] + 2, 3)]


def test_members_come_only_after_a_member_change(client):
    ann, sam, lee = named(client, "Ann"), named(client, "Sam"), named(client, "Lee")
    collection_id = create(client, ann)
    join_as(client, sam, collection_id)
    join_as(client, lee, collection_id, "viewer")
    cursor = one(sync(client, ann), collection_id)["seq"]
    new_page(client, sam, collection_id)
    client.put("/shared/collections/{}".format(collection_id), headers=auth(ann), json={"title": "Porto"})
    c = one(sync(client, ann, {collection_id: cursor}), collection_id)
    assert c["members"] is None and c["title"] == "Porto"  # a collection change is not a member change
    cursor = c["seq"]

    r = client.patch(path(collection_id, "members", lee), headers=auth(ann), json={"role": "editor"})
    assert r.status_code == 200
    c = one(sync(client, ann, {collection_id: cursor}), collection_id)
    assert people(c["members"]) == [
        {"user_id": str(ann), "display_name": "Ann", "role": "owner"},
        {"user_id": str(sam), "display_name": "Sam", "role": "editor"},
        {"user_id": str(lee), "display_name": "Lee", "role": "editor"},
    ]
    cursor = c["seq"]
    # A removed member is not listed (the phone's roles are owner, editor, viewer).
    assert client.delete(path(collection_id, "members", lee), headers=auth(ann)).status_code == 204
    c = one(sync(client, ann, {collection_id: cursor}), collection_id)
    assert [m["user_id"] for m in c["members"]] == [str(ann), str(sam)]
    assert one(sync(client, ann, {collection_id: c["seq"]}), collection_id)["members"] is None


def test_a_display_name_change_reaches_the_other_members(client):
    ann, sam = named(client, "Ann"), named(client, "Sam")
    both = create(client, ann)
    join_as(client, sam, both)
    his = create(client, sam)
    join_as(client, ann, his, "viewer")
    out = create(client, ann)
    join_as(client, sam, out)
    assert client.delete(path(out, "members", sam), headers=auth(ann)).status_code == 204  # removed
    before = {c: seq_of(c) for c in (both, his, out)}
    cursors = {c["id"]: c["seq"] for c in sync(client, ann)["collections"]}

    set_name(client, sam, "Samuel")
    assert {c: seq_of(c) for c in (both, his, out)} == {both: before[both] + 1, his: before[his] + 1, out: before[out]}
    for collection_id in (both, his):
        assert feed(collection_id)[-1][1:] == ("member", sam)
    answer = sync(client, ann, cursors)
    for collection_id in (both, his):
        c = one(answer, collection_id)
        assert [m["display_name"] for m in c["members"] if m["user_id"] == str(sam)] == ["Samuel"]
        assert c["pages"] == []

    # The same name again writes nothing; nor does a name with no collections.
    set_name(client, sam, "Samuel")
    assert seq_of(both) == before[both] + 1
    loner = new_user()
    set_name(client, loner, "Lone")
    set_name(client, loner, "Lonely")
    assert run_sql("SELECT count(*) FROM shared_changes WHERE ref_id = :u", u=loner)[0][0] == 0


def test_a_first_display_name_is_a_change_too(client):
    """Creating needs no name (api #174), so an owner can have members and
    no name yet."""
    ann, sam = new_user(), named(client, "Sam")
    collection_id = create(client, ann)
    join_as(client, sam, collection_id)
    cursor = one(sync(client, sam), collection_id)["seq"]
    assert [m["display_name"] for m in one(sync(client, sam), collection_id)["members"]] == [None, "Sam"]
    set_name(client, ann, "Ann")
    c = one(sync(client, sam, {collection_id: cursor}), collection_id)
    assert [m["display_name"] for m in c["members"]] == ["Ann", "Sam"]


def test_members_carry_joined_at(client):
    """The members sheet shows 'Joined Dec 9' (ios #319): each member's
    joined_at, in server_time's form, as route 6 answers it."""
    ann, sam = named(client, "Ann"), named(client, "Sam")
    collection_id = create(client, ann)
    join_as(client, sam, collection_id)
    run_sql("UPDATE shared_members SET joined_at = '2026-12-09 08:30:00.123456+00' WHERE user_id = :u", u=ann)
    run_sql("UPDATE shared_members SET joined_at = '2026-12-10 17:05:09+02' WHERE user_id = :u", u=sam)
    c = one(sync(client, sam), collection_id)
    assert [(m["user_id"], m["joined_at"]) for m in c["members"]] == [
        (str(ann), "2026-12-09T08:30:00.123Z"),
        (str(sam), "2026-12-10T15:05:09.000Z"),  # UTC
    ]
    # The same instant route 6 answers for that member.
    r = client.patch(path(collection_id, "members", sam), headers=auth(ann), json={"role": "viewer"})
    joined = dt.datetime.fromisoformat(r.json()["joined_at"])
    assert joined == dt.datetime(2026, 12, 10, 15, 5, 9, tzinfo=dt.timezone.utc)


# --- removed -----------------------------------------------------------------------------


def test_removal_while_offline_and_the_other_reasons(client):
    ann, sam = named(client, "Ann"), named(client, "Sam")
    removed, left, deleted, kept = (create(client, ann, t) for t in ("Removed", "Left", "Deleted", "Kept"))
    for collection_id in (removed, left, deleted, kept):
        join_as(client, sam, collection_id)
    phone = Phone(client, sam)
    phone.pull()
    assert set(phone.collections) == {str(c) for c in (removed, left, deleted, kept)}

    # Sam is offline while all of this happens.
    assert client.delete(path(removed, "members", sam), headers=auth(ann)).status_code == 204
    assert client.delete(path(left, "members", sam), headers=auth(sam)).status_code == 204  # his other phone
    assert client.delete("/shared/collections/{}".format(deleted), headers=auth(ann)).status_code == 204
    stranger = uuid.uuid4()
    cursors = dict(phone.cursors(), **{str(stranger).upper(): 7})

    answer = sync(client, sam, cursors)
    assert [c["id"] for c in answer["collections"]] == [str(kept)]
    assert answer["removed"] == sorted(
        [
            {"id": str(removed), "why": "removed"},
            {"id": str(left), "why": "left"},
            {"id": str(deleted), "why": "deleted"},
            {"id": str(stranger), "why": "deleted"},  # never seen: gone as far as the phone knows
        ],
        key=lambda r: r["id"],
    )
    phone.pull()
    assert set(phone.collections) == {str(kept)}
    # The phone tells the writer about a removal and a delete, not a leave (design 5.3).
    assert sorted(phone.notices) == sorted([(str(removed), "removed"), (str(deleted), "deleted")])
    assert phone.state() == truth(sam)

    # The owner lets him back in (deletes the removed row): no row reads as left.
    assert client.delete(path(removed, "members", sam), headers=auth(ann)).status_code == 204
    assert sync(client, sam, {removed: 3})["removed"] == [{"id": str(removed), "why": "left"}]
    # No cursor, no answer: a collection the phone never had is not reported.
    assert sync(client, sam)["removed"] == []


def test_a_deleted_collection_comes_back_as_deleted(client):
    ann, sam = named(client, "Ann"), named(client, "Sam")
    collection_id = create(client, ann)
    join_as(client, sam, collection_id)
    new_page(client, ann, collection_id)
    cursor = one(sync(client, sam), collection_id)["seq"]
    assert client.delete("/shared/collections/{}".format(collection_id), headers=auth(ann)).status_code == 204
    assert feed(collection_id) == []  # the feed went with it
    for user in (ann, sam):
        answer = sync(client, user, {collection_id: cursor})
        assert answer["collections"] == []
        assert answer["removed"] == [{"id": str(collection_id), "why": "deleted"}]


# --- resync, paging -----------------------------------------------------------------------


def test_has_more_pages_200_at_a_time(client):
    ann, sam = named(client, "Ann"), named(client, "Sam")
    collection_id = create(client, ann)
    join_as(client, sam, collection_id)
    ids = seed_pages(collection_id, sam, 450)
    last = seq_of(collection_id)

    first = one(sync(client, sam), collection_id)
    assert (len(first["pages"]), first["has_more"], first["resync"]) == (200, True, False)
    assert first["seq"] == first["pages"][-1]["seq"] == 3 + 200
    assert first["members"] is not None  # cursor 0
    second = one(sync(client, sam, {collection_id: first["seq"]}), collection_id)
    assert (len(second["pages"]), second["has_more"], second["seq"]) == (200, True, 3 + 400)
    assert second["members"] is None  # no member change after the first answer's seq
    third = one(sync(client, sam, {collection_id: second["seq"]}), collection_id)
    assert (len(third["pages"]), third["has_more"], third["seq"]) == (50, False, last)
    assert [p["id"] for p in first["pages"] + second["pages"] + third["pages"]] == ids

    phone = Phone(client, sam)
    assert phone.pull() == 3
    assert phone.state() == truth(sam)


def test_a_resync_carries_page_ids_and_ends_past_200_pages(client):
    ann, sam = named(client, "Ann"), named(client, "Sam")
    collection_id = create(client, ann)
    join_as(client, sam, collection_id)
    seed_pages(collection_id, ann, 445)
    old_phone = Phone(client, sam)
    old_phone.pull()
    assert len(old_phone.collections[str(collection_id)]["pages"]) == 445
    doomed = list(old_phone.collections[str(collection_id)]["pages"])[:10]
    for page_id in doomed:
        delete_page(client, ann, collection_id, page_id)
    added = [new_page(client, sam, collection_id) for _ in range(5)]
    age_feed(collection_id)
    counts = prune()
    # Left: the last change of each of the 440 live pages; the deletes went.
    assert counts["shared_changes"] == seq_of(collection_id) - 440
    assert len(feed(collection_id)) == 440

    # A new phone: cursor 0 is older than the feed, so every answer is a
    # resync with page_ids, and the cursor advances until it ends.
    fresh = Phone(client, sam)
    answers = []
    cursors = {}
    while True:
        c = one(sync(client, sam, cursors), collection_id)
        answers.append(c)
        fresh.apply(c)
        if not c["has_more"]:
            break
        cursors = {collection_id: c["seq"]}
        assert len(answers) < 10
    assert [len(c["pages"]) for c in answers] == [200, 200, 40]
    assert all(c["resync"] and len(c["page_ids"]) == 440 for c in answers)
    assert answers[-1]["seq"] == seq_of(collection_id)
    assert fresh.state() == truth(sam)
    # Then a normal answer: nothing more.
    c = one(sync(client, sam, {collection_id: answers[-1]["seq"]}), collection_id)
    assert (c["resync"], c["pages"], c["page_ids"]) == (False, [], None)

    # The old phone missed the 10 deletes, now pruned: page_ids drops them.
    c = one(sync(client, sam, old_phone.cursors()), collection_id)
    assert c["resync"] and set(map(str, added)) == {p["id"] for p in c["pages"]}
    old_phone.pull()
    assert not set(doomed) & set(old_phone.collections[str(collection_id)]["pages"])
    assert old_phone.state() == truth(sam)


def test_one_answer_holds_at_most_answer_bytes_of_docs(client, monkeypatch):
    """Up to 150 collections of 200 pages of 256 KB would not fit in one
    answer: past the budget, collections say has_more and keep their cursor."""
    import sharing_sync

    ann = named(client, "Ann")
    first, second, third = sorted((create(client, ann, t) for t in "ABC"), key=str)
    doc_bytes = len(json.dumps(make_doc(ann), separators=(",", ":")).encode())
    monkeypatch.setattr(sharing_sync, "ANSWER_BYTES", doc_bytes * 5 + doc_bytes // 2)  # five and a half docs
    ids = {c: seed_pages(c, ann, n) for c, n in ((first, 3), (second, 4), (third, 2))}

    answer = sync(client, ann)
    a, b, c = (one(answer, x) for x in (first, second, third))
    assert (len(a["pages"]), a["has_more"], a["seq"]) == (3, False, seq_of(first))
    assert (len(b["pages"]), b["has_more"]) == (2, True) and b["seq"] == b["pages"][-1]["seq"]
    # Nothing of the third fits: has_more, and its cursor stays (0: it was new).
    assert (c["pages"], c["has_more"], c["seq"], c["members"] is not None) == ([], True, 0, True)
    phone = Phone(client, ann)
    assert phone.pull() == 2
    assert phone.state() == truth(ann)
    assert {cid: list(col["pages"]) for cid, col in phone.collections.items()} == {
        str(x): ids[x] for x in (first, second, third)
    }

    # A page bigger than the whole budget still goes, alone.
    monkeypatch.setattr(sharing_sync, "ANSWER_BYTES", 10)
    big = new_page(client, ann, third, items=3)
    answer = sync(client, ann, phone.cursors())
    assert [p["id"] for c in answer["collections"] for p in c["pages"]] == [str(big)]
    # A collection with nothing new keeps answering normally when the budget is gone.
    assert one(answer, first)["has_more"] is False


def test_a_cursor_ahead_of_the_server_starts_again(client):
    """Only a collection deleted and made again with the same id can get
    there: the phone's pages are not the server's."""
    ann = named(client, "Ann")
    collection_id = create(client, ann)
    page_id = new_page(client, ann, collection_id)
    c = one(sync(client, ann, {collection_id: seq_of(collection_id) + 10}), collection_id)
    assert (c["resync"], c["page_ids"], c["seq"]) == (True, [str(page_id)], seq_of(collection_id))
    assert [p["id"] for p in c["pages"]] == [str(page_id)] and c["members"] is not None


def test_route_14_keeps_the_seq_of_a_page_past_the_prune(client):
    ann = named(client, "Ann")
    collection_id = create(client, ann)
    page_id = new_page(client, ann, collection_id)
    edit(client, ann, collection_id, page_id, 1)
    seq = seq_of(collection_id)
    age_feed()
    prune()
    assert feed(collection_id) == [(seq, "page", page_id)]
    assert client.get(path(collection_id, "pages", page_id), headers=auth(ann)).json()["seq"] == seq
    c = one(sync(client, ann), collection_id)
    assert c["resync"] and [(p["id"], p["seq"]) for p in c["pages"]] == [(str(page_id), seq)]


# --- leave, remove and account deletion (api #177) reach the phones --------------------------


def purge_account(user):
    """DELETE /me's mark, then the hourly pass's purge (purge.run_once)."""
    run_sql("UPDATE users SET deletion_requested_at = now() WHERE id = :u", u=user)

    async def _run():
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            return await purge.run_once(engine, dt.datetime.now(dt.timezone.utc))
        finally:
            await engine.dispose()

    return asyncio.run(_run())


def test_a_leave_reaches_the_other_members_phones(client):
    """Sam's pages and his element on a page made together leave with him
    (sharing_purge.purge_user); Ann's next sync from her old cursor shows it."""
    ann, sam = named(client, "Ann"), named(client, "Sam")
    collection_id = create(client, ann)
    join_as(client, sam, collection_id)
    hers = new_page(client, ann, collection_id)
    his = [new_page(client, sam, collection_id) for _ in range(2)]
    together, mine, theirs = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    r = save(client, ann, collection_id, together, make_doc(ann, [item(element_id=mine)]), mode="together")
    assert r.status_code == 201, r.text
    doc = make_doc(sam, [item(element_id=mine), item(element_id=theirs)],
                   authors={up(mine): str(ann), up(theirs): str(sam)})
    r = save(client, sam, collection_id, together, doc, base=1, mode="together")
    assert r.status_code == 200, r.text
    phone = Phone(client, ann)
    phone.pull()
    cursor = phone.cursors()[str(collection_id)]

    assert client.delete(path(collection_id, "members", sam), headers=auth(sam)).status_code == 204
    c = one(sync(client, ann, {collection_id: cursor}), collection_id)
    assert not c["resync"]
    assert sorted(p["id"] for p in c["pages"] if p["deleted"]) == sorted(map(str, his))
    changed = [p for p in c["pages"] if not p["deleted"]]
    assert [(p["id"], p["version"]) for p in changed] == [(str(together), 3)]  # his element gone
    assert [i["id"] for i in changed[0]["doc"]["memory"]["items"]] == [up(mine)]
    assert people(c["members"]) == [{"user_id": str(ann), "display_name": "Ann", "role": "owner"}]
    phone.pull()
    assert phone.state() == truth(ann)
    assert set(phone.collections[str(collection_id)]["pages"]) == {str(hers), str(together)}
    # Sam's other phone reads his own leave: no notice.
    assert sync(client, sam, {collection_id: cursor})["removed"] == [{"id": str(collection_id), "why": "left"}]


def test_an_owners_account_purge_reaches_the_phones(client):
    """Ann deletes her account. Lisbon passes to Sam, the editor who joined
    first, without her pages; Porto, with only a viewer left, is deleted."""
    ann, sam, lee = named(client, "Ann"), named(client, "Sam"), named(client, "Lee")
    lisbon = create(client, ann, "Lisbon")
    join_as(client, sam, lisbon)
    join_as(client, lee, lisbon, "viewer")
    hers = [new_page(client, ann, lisbon) for _ in range(2)]
    his = new_page(client, sam, lisbon)
    porto = create(client, ann, "Porto")
    join_as(client, lee, porto, "viewer")
    new_page(client, ann, porto)
    sams, lees = Phone(client, sam), Phone(client, lee)
    sams.pull()
    lees.pull()
    old = {sam: sams.cursors(), lee: lees.cursors()}

    counts = purge_account(ann)
    assert (counts["users"], counts["users_failed"]) == (1, 0)

    c = one(sync(client, sam, old[sam]), lisbon)
    assert (c["owner_id"], c["role"], c["resync"]) == (str(sam), "owner", False)
    assert sorted(p["id"] for p in c["pages"]) == sorted(map(str, hers))
    assert all(p["deleted"] for p in c["pages"])
    assert people(c["members"]) == [
        {"user_id": str(sam), "display_name": "Sam", "role": "owner"},
        {"user_id": str(lee), "display_name": "Lee", "role": "viewer"},
    ]
    answer = sync(client, lee, old[lee])
    assert answer["removed"] == [{"id": str(porto), "why": "deleted"}]
    assert one(answer, lisbon)["owner_id"] == str(sam)
    for phone in (sams, lees):
        phone.pull()
        assert phone.state() == truth(phone.user)
    assert set(sams.collections[str(lisbon)]["pages"]) == {str(his)}
    assert lees.notices == [(str(porto), "deleted")]


# --- the property: any cursor reaches the same state --------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_interleaved_writes_reach_the_same_state_from_any_cursor(client, monkeypatch, seed):
    """Two users write in turn into two collections (pages saved, edited,
    deleted; titles, names, roles, a leave and a join; the feed pruned now
    and then). Phones copied at random moments, each with its own cursors,
    pull at the end and must all hold what the database holds. Three pages
    per answer, so paging and resyncs over several answers happen often."""
    import sharing_sync

    monkeypatch.setattr(sharing_sync, "PAGE_LIMIT", 3)
    # About four docs an answer: the budget cuts answers across collections too.
    monkeypatch.setattr(sharing_sync, "ANSWER_BYTES", 4000)
    no_limits()
    rnd = random.Random(seed)
    ann, sam, lee = named(client, "Ann"), named(client, "Sam"), named(client, "Lee")
    c1 = create(client, ann, "Ann's")
    join_as(client, sam, c1, "editor")
    join_as(client, lee, c1, "viewer")
    c2 = create(client, sam, "Sam's")
    join_as(client, ann, c2, "viewer")
    pages = {c1: {}, c2: {}}  # page id -> [author, version]
    lee_in = True
    live = {u: Phone(client, u, page_limit=3) for u in (ann, sam, lee)}
    saved = []

    def writable(user):
        return [c1] if user == ann else [c1, c2]

    for _ in range(60):
        op = rnd.choice(["new", "new", "edit", "edit", "delete", "title", "name", "role", "lee", "prune"])
        user = rnd.choice([ann, sam])
        if op == "new":
            collection_id = rnd.choice(writable(user))
            page_id = new_page(client, user, collection_id, items=rnd.randint(0, 3))
            pages[collection_id][page_id] = [user, 1]
        elif op == "edit":
            mine = [(c, p) for c in writable(user) for p, (a, _) in pages[c].items() if a == user]
            if mine:
                collection_id, page_id = rnd.choice(mine)
                version = pages[collection_id][page_id][1]
                pages[collection_id][page_id][1] = edit(client, user, collection_id, page_id, version,
                                                        items=rnd.randint(0, 3))
        elif op == "delete":
            # Ann owns c1 (any page there), Sam owns c2 and his own pages in c1.
            mine = [(c1, p) for p, (a, _) in pages[c1].items() if user == ann or a == sam]
            mine += [(c2, p) for p in pages[c2]] if user == sam else []
            if mine:
                collection_id, page_id = rnd.choice(mine)
                delete_page(client, user, collection_id, page_id)
                del pages[collection_id][page_id]
        elif op == "title":
            collection_id = c1 if user == ann else c2
            r = client.put("/shared/collections/{}".format(collection_id), headers=auth(user),
                           json={"title": "T{}".format(rnd.randint(0, 9))})
            assert r.status_code in (200, 201)
        elif op == "name":
            set_name(client, rnd.choice([ann, sam, lee]), "N{}".format(rnd.randint(0, 9)))
        elif op == "role" and lee_in:
            role = rnd.choice(["editor", "viewer"])
            r = client.patch(path(c1, "members", lee), headers=auth(ann), json={"role": role})
            assert r.status_code == 200
        elif op == "lee":
            if lee_in:
                assert client.delete(path(c1, "members", lee), headers=auth(lee)).status_code == 204
            else:
                join_as(client, lee, c1, "viewer")
            lee_in = not lee_in
        elif op == "prune":
            age_feed()
            prune()
        if rnd.random() < 0.3:
            saved.append(live[rnd.choice([ann, sam, lee])].copy())
        if rnd.random() < 0.3:
            live[rnd.choice([ann, sam, lee])].pull()

    phones = saved + list(live.values()) + [Phone(client, u, page_limit=3) for u in (ann, sam, lee)]
    for phone in phones:
        phone.pull()
        assert phone.state() == truth(phone.user)


# --- one snapshot ------------------------------------------------------------------------


def test_the_answer_is_one_snapshot(client, monkeypatch):
    """A save that commits while sync is reading does not show up half: the
    page and the seq come from the same snapshot."""
    import sharing_sync

    ann = named(client, "Ann")
    collection_id = create(client, ann)
    page_id = new_page(client, ann, collection_id)
    before = seq_of(collection_id)
    original = sharing_sync._pages
    calls = []

    async def save_meanwhile(*args, **kwargs):
        if not calls:
            calls.append(1)
            # Another request's save, committed on its own connection
            # (route 13's writes: version + 1, the seq, one page change).
            writer = threading.Thread(target=run_sql, args=(
                "WITH p AS (UPDATE shared_pages SET version = version + 1 WHERE id = :p RETURNING id), "
                "s AS (UPDATE shared_collections SET seq = seq + 1 WHERE id = :c RETURNING seq) "
                "INSERT INTO shared_changes (collection_id, seq, kind, ref_id) "
                "SELECT :c, s.seq, 'page', p.id FROM s, p",
            ), kwargs={"p": page_id, "c": collection_id})
            writer.start()
            writer.join()
        return await original(*args, **kwargs)

    monkeypatch.setattr(sharing_sync, "_pages", save_meanwhile)
    c = one(sync(client, ann, {collection_id: before - 1}), collection_id)
    assert calls and seq_of(collection_id) == before + 1  # the save committed mid-read
    assert c["seq"] == before
    assert [(p["id"], p["seq"], p["version"]) for p in c["pages"]] == [(str(page_id), before, 1)]
    c = one(sync(client, ann, {collection_id: c["seq"]}), collection_id)
    assert [(p["id"], p["seq"], p["version"]) for p in c["pages"]] == [(str(page_id), before + 1, 2)]


# --- editing, blocks -----------------------------------------------------------------------


def test_editing_lists_running_presence_of_members(client):
    ann, sam, lee = named(client, "Ann"), named(client, "Sam"), named(client, "Lee")
    collection_id = create(client, ann)
    join_as(client, sam, collection_id)
    join_as(client, lee, collection_id)
    page_id = new_page(client, sam, collection_id)
    other = new_page(client, ann, collection_id)  # the owner's: it stays when Lee goes
    cursor = one(sync(client, ann), collection_id)["seq"]
    r = client.put(path(collection_id, "pages", page_id, "presence"), headers=auth(sam), json={"editing": True})
    assert r.status_code == 204
    assert client.delete(path(collection_id, "members", lee), headers=auth(ann)).status_code == 204
    cursor_after = seq_of(collection_id)
    # An expired row, and a running row of a member removed since. Removal
    # deletes their rows (api #177); sync must not show one that is left.
    run_sql("INSERT INTO shared_presence (page_id, user_id, until) VALUES (:p, :u, now() - interval '1 second')",
            p=other, u=ann)
    run_sql("INSERT INTO shared_presence (page_id, user_id, until) VALUES (:p, :u, now() + interval '40 seconds')",
            p=other, u=lee)
    assert run_sql("SELECT count(*) FROM shared_presence")[0][0] == 3

    answer = sync(client, ann, {collection_id: cursor_after})
    c = one(answer, collection_id)
    assert c["pages"] == [] and c["seq"] == cursor_after  # presence is not in the feed: shown anyway
    assert [(e["page_id"], e["user_id"]) for e in c["editing"]] == [(str(page_id), str(sam))]
    until = dt.datetime.strptime(c["editing"][0]["until"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=dt.timezone.utc)
    server = dt.datetime.strptime(answer["server_time"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=dt.timezone.utc)
    assert dt.timedelta(seconds=40) < until - server <= dt.timedelta(seconds=45)
    assert one(sync(client, sam, {collection_id: cursor}), collection_id)["editing"] == c["editing"]

    r = client.put(path(collection_id, "pages", page_id, "presence"), headers=auth(sam), json={"editing": False})
    assert r.status_code == 204
    assert one(sync(client, ann, {collection_id: cursor_after}), collection_id)["editing"] == []


def test_blocked_user_ids_are_listed_and_their_pages_still_come(client):
    ann, sam, lee = named(client, "Ann"), named(client, "Sam"), named(client, "Lee")
    collection_id = create(client, ann)
    join_as(client, sam, collection_id)
    page_id = new_page(client, sam, collection_id)
    for blocked in (sam, lee):
        run_sql("INSERT INTO shared_blocks (blocker_id, blocked_id) VALUES (:a, :b)", a=ann, b=blocked)
    answer = sync(client, ann)
    assert answer["blocked_user_ids"] == sorted([str(sam), str(lee)])
    assert [p["id"] for p in one(answer, collection_id)["pages"]] == [str(page_id)]  # hiding is the app's
    assert sync(client, sam)["blocked_user_ids"] == []  # only the caller's own blocks


# --- the body ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {"cursors": []},
        {"cursors": {"not-a-uuid": 1}},
        {"cursors": {"00000000-0000-4000-8000-000000000001": -1}},
        {"cursors": {"00000000-0000-4000-8000-000000000001": 1.5}},
        {"cursors": {"00000000-0000-4000-8000-000000000001": "3"}},
        {"cursors": {"00000000-0000-4000-8000-000000000001": True}},
        {"cursors": {"00000000-0000-4000-8000-000000000001": None}},
        {"cursors": {"00000000-0000-4000-8000-000000000001": 2**63}},
        {"cursors": {str(uuid.uuid4()): 1 for _ in range(501)}},
        None,
    ],
)
def test_a_body_that_does_not_parse_is_invalid_request(client, body):
    user = new_user()
    r = client.post("/shared/sync", headers=auth(user), json=body)
    assert r.status_code == 422 and reason(r) == "invalid_request", r.text


def test_an_empty_body_and_500_cursors_are_fine_and_auth_is_needed(client):
    user = new_user()
    assert client.post("/shared/sync", headers=auth(user), json={}).json()["collections"] == []
    many = {str(uuid.uuid4()): 1 for _ in range(500)}
    assert len(client.post("/shared/sync", headers=auth(user), json={"cursors": many}).json()["removed"]) == 500
    assert client.post("/shared/sync", json={"cursors": {}}).status_code == 401


# --- the call limit (design 6.5) ---------------------------------------------------------------


def test_300_calls_a_minute_per_user_across_the_shared_routes(client):
    clock = Clock()
    main.app.state.share_limits.calls.clock = clock
    ann, sam = new_user(), new_user()
    collection_id = create(client, ann)  # 1
    link = token_for(add_link_row(collection_id))
    page_id = new_page(client, ann, collection_id)  # 2
    calls = 2
    for i in range(298):
        if i % 3 == 0:
            r = client.get("/shared/profile", headers=auth(ann))
        elif i % 3 == 1:
            r = post_sync(client, ann)
        else:
            r = client.get(path(collection_id, "pages", page_id), headers=auth(ann))
        assert r.status_code == 200, (i, r.text)
        calls += 1
    assert calls == 300
    for request in (
        lambda: post_sync(client, ann),
        lambda: client.get("/shared/profile", headers=auth(ann)),
        lambda: client.post("/shared/sync", headers=auth(ann), json={"cursors": []}),  # before the body is read
        lambda: client.put(path(collection_id, "pages", page_id, "presence"), headers=auth(ann),
                           json={"editing": False}),
    ):
        r = request()
        assert r.status_code == 429 and reason(r) == "rate_limited", r.text
        assert r.headers["Retry-After"] == "60"
    # The public preview counts per IP, not here; another user has a minute of their own.
    assert client.get("/shared/links/" + link, headers=auth(ann)).status_code == 200
    assert post_sync(client, sam).status_code == 200
    clock.now += 30
    assert post_sync(client, ann).status_code == 429
    clock.now += 30
    assert post_sync(client, ann).status_code == 200


def test_a_refused_call_still_counts(client):
    clock = Clock()
    main.app.state.share_limits.calls.clock = clock
    user = new_user()
    for _ in range(300):
        r = client.post("/shared/sync", headers=auth(user), json={"cursors": []})
        assert r.status_code == 422
    assert post_sync(client, user).status_code == 429


def test_every_signed_in_shared_route_counts_and_the_user_is_read_once(client, monkeypatch):
    from fastapi.routing import APIRoute

    shared = [r for r in main.app.routes if isinstance(r, APIRoute) and r.path.startswith("/shared/")]
    assert "/shared/sync" in {r.path for r in shared}
    for route in shared:
        limited = sharing.count_call in [d.call for d in route.dependant.dependencies]
        assert limited == (route.path != "/shared/links/{token}" or "POST" in route.methods), route.path
    signer = main.app.state.signer
    verified = []
    real = signer.verify

    def counting(token):
        verified.append(1)
        return real(token)

    user = new_user()
    headers = auth(user)
    monkeypatch.setattr(signer, "verify", counting)
    assert client.post("/shared/sync", headers=headers, json={}).status_code == 200
    assert len(verified) == 1  # count_call and the route share one current_user


# --- the hourly pass ---------------------------------------------------------------------------


def test_the_hourly_pass_prunes_old_changes_and_expired_presence(client):
    ann, sam = named(client, "Ann"), named(client, "Sam")
    collection_id = create(client, ann)  # 1 collection, 2 member
    join_as(client, sam, collection_id)  # 3 member
    page = new_page(client, sam, collection_id)  # 4
    edit(client, sam, collection_id, page, 1)  # 5
    gone = new_page(client, sam, collection_id)  # 6
    delete_page(client, ann, collection_id, gone)  # 7
    young = new_page(client, ann, collection_id)  # 8
    age_feed(collection_id, upto=7)
    other = create(client, sam)  # another collection, young
    run_sql("INSERT INTO shared_presence (page_id, user_id, until) VALUES (:p, :u, now() - interval '1 second')",
            p=page, u=sam)
    run_sql("INSERT INTO shared_presence (page_id, user_id, until) VALUES (:p, :u, now() + interval '30 seconds')",
            p=young, u=ann)

    assert prune() == {"shared_changes": 6, "shared_presence": 1}
    # Kept: the old last change of a live page, and everything younger.
    assert [row[0] for row in feed(collection_id)] == [5, 8]
    assert [row[0] for row in feed(other)] == [1, 2]
    assert [tuple(r) for r in run_sql("SELECT page_id FROM shared_presence")] == [(young,)]
    assert prune() == {"shared_changes": 0, "shared_presence": 0}  # safe to run again
    phone = Phone(client, ann)
    phone.pull()
    assert one(sync(client, ann), collection_id)["resync"]
    assert phone.state() == truth(ann)


def test_a_failing_step_of_the_hourly_pass_does_not_stop_the_others(monkeypatch):
    sleeps, done = [], []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:
            raise asyncio.CancelledError

    def failing(name):
        async def step(*args):
            done.append(name)
            raise RuntimeError("down")

        return step

    monkeypatch.setattr(purge.asyncio, "sleep", fake_sleep)
    for name in ("purge_accounts", "delete_expired", "sweep_shared_files", "prune_shared_feed"):
        monkeypatch.setattr(purge, name, failing(name))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(purge.run_forever(None, None))
    assert done == ["purge_accounts", "delete_expired", "sweep_shared_files", "prune_shared_feed"] * 2
