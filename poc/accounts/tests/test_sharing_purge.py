"""What leaves the server with a person (collaboration v0, api #177;
design 1.7 and 9.1-9.2, decisions Q3 A and Q4 A): leave, remove and the
account purge, against a real Postgres, with R2 faked at the HTTP level
(tests/fake_r2.py), so nothing leaves the process.

Pages are made through the routes, the way the phone makes them: files
registered and uploaded first, docs with upper-case ids, and pages made
together saved by each author in turn. sharing_purge is imported only
inside the tests that call it, so on a branch without it each test fails
on its own."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy.pool import NullPool

import db
import purge
from tests.conftest import TEST_URL, run_sql
from tests.fake_r2 import key
from tests.test_sharing import auth, client, create, feed, get_link, live_links, path, roles  # noqa: F401
from tests.test_sharing_constraints import add_block, add_profile, add_report
from tests.test_sharing_pages import (  # noqa: F401 -- r2 is a fixture
    asset,
    item,
    make_doc,
    page_row,
    queued,
    r2,
    save,
    sweep,
    up,
    upload,
)
from tests.test_usage import new_user

DAY = dt.timedelta(days=1)
SHARED_COUNTS = (
    "shared_pages_deleted",
    "shared_pages_changed",
    "shared_pages_passed",
    "shared_collections_passed",
    "shared_collections_deleted",
    "shared_links_revoked",
    "shared_files_queued",
)


# --- set-up -----------------------------------------------------------------------------


def member(collection_id, user, role="editor", joined_ago=DAY):
    run_sql(
        "INSERT INTO shared_members (collection_id, user_id, role, joined_at) "
        "VALUES (:c, :u, :r, now() - CAST(:ago AS interval))",
        c=collection_id, u=user, r=role, ago=joined_ago,
    )


def mark_deleted(user_id):
    run_sql("UPDATE users SET deletion_requested_at = now() WHERE id = :u", u=user_id)


def run_purge():
    async def run():
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            return await purge.run_once(engine, dt.datetime.now(dt.timezone.utc))
        finally:
            await engine.dispose()

    return asyncio.run(run())


def purge_user(user_id, collection_id=None):
    import sharing_purge

    async def run():
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            async with engine.begin() as conn:
                return await sharing_purge.purge_user(conn, user_id, collection_id)
        finally:
            await engine.dispose()

    return asyncio.run(run())


def contribute(client, r2, user, collection_id, page_id, photos=1, mode="together", snapshot=False, backdrop=False):
    """Saves the page as `user` with `photos` new photo elements of theirs
    (each with its file), on the version stored (or creates it), as the
    phone does after a merge; optionally with a new snapshot or backdrop
    of theirs."""
    row = page_row(page_id)
    doc, base = (make_doc(user, []), 0) if row is None else (row[5], row[0])
    files = [upload(client, r2, user, collection_id, page_id=page_id) for _ in range(photos)]
    new = [item("image", f) for f in files]
    doc["memory"]["items"] = doc["memory"]["items"] + new
    doc["authors"] = dict(doc["authors"], **{i["id"]: up(user) for i in new})
    backdrop_id = upload(client, r2, user, collection_id, kind="backdrop", page_id=page_id) if backdrop else None
    if backdrop_id:
        doc["memory"]["backgroundFileName"] = "{}.jpg".format(up(backdrop_id))
    snap = upload(client, r2, user, collection_id, kind="snapshot", page_id=page_id) if snapshot else None
    r = save(client, user, collection_id, page_id, doc, base=base, mode=mode, snapshot=snap)
    assert r.status_code == (201 if base == 0 else 200), r.text
    return SimpleNamespace(elements=[uuid.UUID(i["id"]) for i in new], files=files, snapshot=snap, backdrop=backdrop_id)


def authors(page_id):
    """Element id -> author, from the stored doc; items and authors agree."""
    doc = page_row(page_id)[5]
    found = {uuid.UUID(k): uuid.UUID(v) for k, v in doc["authors"].items()}
    assert {uuid.UUID(i["id"]) for i in doc["memory"]["items"]} == set(found)
    return found


def keys(collection_id, *asset_ids):
    return {key(collection_id, a) for a in asset_ids}


def files_of(user):
    return {row[0] for row in run_sql("SELECT id FROM shared_assets WHERE uploader_id = :u", u=user)}


def tail(collection_id, since):
    return sorted(((kind, ref) for _, kind, ref in feed(collection_id)[since:]), key=str)


def leave_or_remove(client, actor, collection_id, user):
    return client.delete(path(collection_id, "members", user), headers=auth(actor))


def owner_of(collection_id):
    rows = run_sql("SELECT owner_id FROM shared_collections WHERE id = :c", c=collection_id)
    return rows[0][0] if rows else None


def count(table, where="true", **params):
    return run_sql("SELECT count(*) FROM {} WHERE {}".format(table, where), **params)[0][0]


def zero_counts():
    return dict.fromkeys(SHARED_COUNTS, 0)


class _Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def purge_log():
    """The purge's log records. The service's "accounts" logger does not
    propagate (main.py), so caplog would not see them."""
    handler = _Records()
    logger = logging.getLogger("accounts.purge")
    logger.addHandler(handler)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)


# --- the account purge (design 9.1) -----------------------------------------------------


def test_an_owner_who_deletes_their_account_leaves_the_collection_to_the_editor_who_joined_first(client, r2):
    ann, sam, kim, vic = (new_user() for _ in range(4))
    collection_id = create(client, ann)
    member(collection_id, kim, "editor", joined_ago=1 * DAY)
    member(collection_id, sam, "editor", joined_ago=2 * DAY)  # the first editor
    member(collection_id, vic, "viewer", joined_ago=3 * DAY)  # joined earlier, but a viewer
    anns_page = uuid.uuid4()
    anns = contribute(client, r2, ann, collection_id, anns_page, photos=2, mode="own", snapshot=True)
    sams_page = uuid.uuid4()
    sams = contribute(client, r2, sam, collection_id, sams_page, mode="own")
    by_sam = uuid.uuid4()  # made together: Sam's, then Ann adds a photo and a snapshot
    sam_adds = contribute(client, r2, sam, collection_id, by_sam)
    ann_adds = contribute(client, r2, ann, collection_id, by_sam, snapshot=True)
    by_ann = uuid.uuid4()  # made together: Ann's, then Kim adds a photo
    ann_starts = contribute(client, r2, ann, collection_id, by_ann)
    kim_adds = contribute(client, r2, kim, collection_id, by_ann)
    pending = upload(client, r2, ann, collection_id)  # registered, never saved
    anns_link = uuid.UUID(get_link(client, ann, collection_id, "viewer").json()["link_id"])
    sams_link = uuid.UUID(get_link(client, sam, collection_id, "editor").json()["link_id"])
    add_profile(ann, "Ann")
    add_block(ann, kim)
    add_block(kim, ann)
    by_her = add_report(collection_id, reporter_id=ann, reported_user_id=sam)
    about_her = add_report(collection_id, reporter_id=kim, reported_user_id=ann)
    url = path(collection_id, "pages", by_sam, "presence")
    assert client.put(url, headers=auth(ann), json={"editing": True}).status_code == 204
    since = len(feed(collection_id))
    mark_deleted(ann)

    counts = run_purge()
    assert counts["users"] == 1 and counts["users_failed"] == 0
    assert {k: counts[k] for k in SHARED_COUNTS} == dict(
        zero_counts(),
        shared_pages_deleted=1,  # her own page
        shared_pages_changed=2,  # Sam's page without her photo; hers, now Kim's
        shared_pages_passed=1,
        shared_collections_passed=1,
        shared_links_revoked=1,
        shared_files_queued=7,  # 2 photos and a snapshot, 2 photos, a snapshot, the pending file
    )
    assert run_sql("SELECT id FROM users WHERE id = :u", u=ann) == []

    # Q4 A: Sam joined first of the editors, so the collection is Sam's.
    assert owner_of(collection_id) == sam
    assert roles(collection_id) == {sam: "owner", kim: "editor", vic: "viewer"}
    # Her own page and every file she uploaded are gone; their keys are queued.
    assert page_row(anns_page) is None
    assert files_of(ann) == set()
    her_files = anns.files + [anns.snapshot] + ann_adds.files + [ann_adds.snapshot] + ann_starts.files + [pending]
    assert queued() == keys(collection_id, *her_files)
    # Sam's page made together keeps Sam's photo only, as a new version
    # without a snapshot (none of her elements survives in a preview).
    version, _, _, author, mode, doc, snapshot, stale, updated_by = page_row(by_sam)
    assert (version, author, mode, snapshot, stale, updated_by) == (3, sam, "together", None, True, None)
    assert authors(by_sam) == {sam_adds.elements[0]: sam}
    # The page she made, which holds Kim's photo, passes to Kim.
    assert page_row(by_ann)[3] == kim and page_row(by_ann)[0] == 3
    assert authors(by_ann) == {kim_adds.elements[0]: kim}
    # The others' pages and files are untouched.
    assert page_row(sams_page)[0] == 1
    for asset_id in sams.files + sam_adds.files + kim_adds.files:
        assert asset(asset_id)[0] == "ready"
    # The link she made no longer works; Sam's does.
    assert live_links(collection_id, "viewer") == [] and live_links(collection_id, "editor") == [sams_link]
    assert count("shared_links", "id = :l AND revoked_at IS NOT NULL", l=anns_link) == 1
    # Reports are kept with her id set to null; her profile, blocks and presence are gone.
    assert run_sql("SELECT id, reporter_id, reported_user_id FROM shared_reports ORDER BY created_at") == [
        (by_her, None, sam), (about_her, kim, None),
    ]
    assert count("shared_profiles", "user_id = :u", u=ann) == 0
    assert count("shared_blocks") == 0 and count("shared_presence") == 0
    # One change per page, then the collection, the new owner and her membership.
    assert tail(collection_id, since) == sorted(
        [("page", by_sam), ("page", by_ann), ("page", anns_page), ("collection", collection_id),
         ("member", sam), ("member", ann)],
        key=str,
    )
    # The pages still save: a save on the old version is told the new one.
    doc = page_row(by_sam)[5]
    r = save(client, sam, collection_id, by_sam, doc, base=2, mode="together")
    assert r.status_code == 409 and r.json()["current_version"] == 3
    assert save(client, sam, collection_id, by_sam, doc, base=3, mode="together").status_code == 200
    # Nothing is left to do.
    assert set(run_purge().values()) == {0}


@pytest.mark.parametrize("others", ["nobody", "viewers"])
def test_an_owner_with_no_editor_left_takes_the_collection_and_its_files_with_them(client, r2, others):
    """The collection is deleted even when viewers remain (Q4 A). A removed
    member is not an editor either."""
    ann = new_user()
    collection_id = create(client, ann)
    if others == "viewers":
        for n in range(2):
            member(collection_id, new_user(), "viewer", joined_ago=(n + 1) * DAY)
    member(collection_id, new_user(), "removed", joined_ago=5 * DAY)
    page = contribute(client, r2, ann, collection_id, uuid.uuid4(), photos=2, mode="own", snapshot=True)
    pending = upload(client, r2, ann, collection_id)
    get_link(client, ann, collection_id, "viewer")
    # Her membership elsewhere goes too; that collection stays.
    elsewhere = create(client, new_user())
    member(elsewhere, ann, "viewer")
    mark_deleted(ann)

    counts = run_purge()
    assert counts["users"] == 1
    assert counts["shared_collections_deleted"] == 1 and counts["shared_collections_passed"] == 0
    assert counts["shared_files_queued"] == 4
    assert queued() == keys(collection_id, *page.files, page.snapshot, pending)
    for table in ("shared_collections", "shared_members", "shared_links", "shared_pages", "shared_assets",
                  "shared_changes"):
        column = "id" if table == "shared_collections" else "collection_id"
        assert count(table, "{} = :c".format(column), c=collection_id) == 0, table
    assert owner_of(elsewhere) is not None and ann not in roles(elsewhere)


def test_ownership_does_not_pass_to_an_editor_whose_account_is_being_deleted(client, r2):
    """Sam joined first but deleted his account too; Ann's purge runs first
    (as at Ann's sign-in), so the collection passes to Kim."""
    ann, sam, kim = new_user(), new_user(), new_user()
    collection_id = create(client, ann)
    member(collection_id, sam, "editor", joined_ago=2 * DAY)
    member(collection_id, kim, "editor", joined_ago=1 * DAY)
    mark_deleted(ann)
    mark_deleted(sam)

    async def purge_ann():
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            async with engine.begin() as conn:
                return await purge.purge_account(conn, ann)
        finally:
            await engine.dispose()

    assert asyncio.run(purge_ann())["shared_collections_passed"] == 1
    assert owner_of(collection_id) == kim
    assert roles(collection_id) == {kim: "owner", sam: "editor"}


def test_an_r2_failure_leaves_the_purged_files_queued_for_the_next_pass(client, r2):
    ann = new_user()
    collection_id = create(client, ann)
    page = contribute(client, r2, ann, collection_id, uuid.uuid4(), photos=2, mode="own", snapshot=True)
    mark_deleted(ann)
    assert run_purge()["users"] == 1
    waiting = keys(collection_id, *page.files, page.snapshot)
    assert queued() == waiting and waiting <= set(r2.objects)

    r2.down = True
    swept = sweep(r2.store)
    assert swept["r2_deleted"] == 0 and swept["r2_failed_batches"] == 1 and swept["r2_queued"] == 3
    assert queued() == waiting and waiting <= set(r2.objects)

    r2.down = False
    swept = sweep(r2.store)
    assert swept["r2_deleted"] == 3 and swept["r2_queued"] == 0
    assert queued() == set() and not waiting & set(r2.objects)


def test_an_account_that_cannot_be_purged_is_logged_and_skipped_and_the_others_go_on(client, r2, purge_log):
    """One transaction per account (the #173 review): an account that still
    fails (here a row that refers to it and that the purge does not know)
    is logged by id and left for the next pass; the other marked accounts
    and the retention deletes are not held up."""
    ann, bob, sam = new_user(), new_user(), new_user()
    anns = create(client, ann)
    member(anns, sam, "editor")
    anns_page_id = uuid.uuid4()
    anns_page = contribute(client, r2, ann, anns, anns_page_id, mode="own")
    bobs = create(client, bob)
    contribute(client, r2, bob, bobs, uuid.uuid4(), mode="own")
    run_sql(
        "INSERT INTO sessions (user_id, family_id, token_hash, expires_at) "
        "VALUES (:u, gen_random_uuid(), 'expired', now() - interval '1 second')",
        u=sam,
    )
    mark_deleted(ann)
    mark_deleted(bob)
    run_sql("CREATE TABLE purge_test_blocker (user_id uuid NOT NULL REFERENCES users (id))")
    try:
        run_sql("INSERT INTO purge_test_blocker (user_id) VALUES (:u)", u=ann)
        counts = run_purge()
        assert counts["users"] == 1 and counts["users_failed"] == 1
        assert counts["sessions"] == 1  # the retention deletes ran
        assert counts["shared_collections_deleted"] == 1  # Bob's
        assert run_sql("SELECT id FROM users WHERE deletion_requested_at IS NOT NULL") == [(ann,)]
        assert owner_of(bobs) is None
        # Ann's transaction rolled back whole: nothing of hers moved or queued.
        assert owner_of(anns) == ann and page_row(anns_page_id)[0] == 1
        assert files_of(ann) == set(anns_page.files) and queued() & keys(anns, *anns_page.files) == set()
        failed = [r for r in purge_log if r.getMessage() == "account purge failed"]
        assert len(failed) == 1
        assert failed[0].user_id == str(ann) and failed[0].error == "IntegrityError"
        text = " ".join(str(v) for v in vars(failed[0]).values())
        for other in (bob, sam, anns, bobs):
            assert str(other) not in text
    finally:
        run_sql("DROP TABLE purge_test_blocker")

    counts = run_purge()
    assert counts["users"] == 1 and counts["users_failed"] == 0 and counts["shared_collections_passed"] == 1
    assert owner_of(anns) == sam and run_sql("SELECT count(*) FROM users WHERE id = :u", u=ann) == [(0,)]


def test_purge_py_prints_the_shared_counts_next_to_the_others(client, r2, capsys):
    ann = new_user()
    collection_id = create(client, ann)
    contribute(client, r2, ann, collection_id, uuid.uuid4(), photos=2, mode="own")
    mark_deleted(ann)
    assert asyncio.run(purge._main()) == 0
    out = capsys.readouterr().out.splitlines()
    for line in ("users: 1 row(s) deleted", "users_failed: 0", "sessions: 0 row(s) deleted",
                 "shared_collections_deleted: 1", "shared_pages_deleted: 0", "shared_files_queued: 2",
                 "r2_queued: 2"):
        assert line in out, out


# --- leave and remove (design 9.2) --------------------------------------------------------


def test_leaving_takes_the_members_pages_elements_and_files_with_them(client, r2):
    ann, sam, kim = new_user(), new_user(), new_user()
    collection_id = create(client, ann)
    member(collection_id, sam, "editor", joined_ago=2 * DAY)
    member(collection_id, kim, "editor", joined_ago=1 * DAY)
    sams_page = uuid.uuid4()
    sams = contribute(client, r2, sam, collection_id, sams_page, photos=2, mode="own", snapshot=True)
    by_ann = uuid.uuid4()  # Ann's, with a photo of Sam's and his snapshot
    ann_starts = contribute(client, r2, ann, collection_id, by_ann)
    sam_adds = contribute(client, r2, sam, collection_id, by_ann, snapshot=True)
    by_sam = uuid.uuid4()  # Sam's, with a photo of Kim's: it passes to Kim
    sam_starts = contribute(client, r2, sam, collection_id, by_sam)
    kim_adds = contribute(client, r2, kim, collection_id, by_sam)
    empty = uuid.uuid4()  # Ann started it, only Sam added to it: left empty, deleted
    contribute(client, r2, ann, collection_id, empty, photos=0)
    sam_fills = contribute(client, r2, sam, collection_id, empty)
    untouched = uuid.uuid4()  # Kim's alone
    contribute(client, r2, kim, collection_id, untouched)
    pending = upload(client, r2, sam, collection_id)
    sams_link = uuid.UUID(get_link(client, sam, collection_id, "editor").json()["link_id"])
    url = path(collection_id, "pages", by_ann, "presence")
    assert client.put(url, headers=auth(sam), json={"editing": True}).status_code == 204
    since = len(feed(collection_id))

    r = leave_or_remove(client, sam, collection_id, sam)
    assert r.status_code == 204, r.text

    assert roles(collection_id) == {ann: "owner", kim: "editor"}
    assert page_row(sams_page) is None and page_row(empty) is None
    assert authors(by_ann) == {ann_starts.elements[0]: ann}
    assert page_row(by_ann)[6:9] == [None, True, None]  # snapshot dropped, stale, updated_by cleared
    assert page_row(by_sam)[3] == kim and authors(by_sam) == {kim_adds.elements[0]: kim}
    assert page_row(untouched)[0] == 1
    assert files_of(sam) == set()
    assert queued() == keys(
        collection_id, *sams.files, sams.snapshot, *sam_adds.files, sam_adds.snapshot, *sam_starts.files,
        *sam_fills.files, pending,
    )
    for asset_id in ann_starts.files + kim_adds.files:
        assert asset(asset_id)[0] == "ready"
    assert count("shared_presence") == 0
    # The links they made are the collection's: they stay.
    assert live_links(collection_id, "editor") == [sams_link]
    # Their membership first, then one change per page.
    changes = [(kind, ref) for _, kind, ref in feed(collection_id)[since:]]
    assert changes[0] == ("member", sam)
    assert sorted(changes[1:], key=str) == sorted(
        [("page", sams_page), ("page", by_ann), ("page", by_sam), ("page", empty)], key=str
    )
    # The pages that stay still save, on their new version.
    doc = page_row(by_ann)[5]
    assert save(client, ann, collection_id, by_ann, doc, base=page_row(by_ann)[0], mode="together").status_code == 200


def test_removing_a_member_takes_their_content_and_letting_them_back_finds_nothing_more(client, r2):
    ann, sam = new_user(), new_user()
    collection_id = create(client, ann)
    member(collection_id, sam, "editor")
    sams_page = uuid.uuid4()
    sams = contribute(client, r2, sam, collection_id, sams_page, mode="own")
    by_ann = uuid.uuid4()
    ann_starts = contribute(client, r2, ann, collection_id, by_ann)
    sam_adds = contribute(client, r2, sam, collection_id, by_ann)
    since = len(feed(collection_id))

    assert leave_or_remove(client, ann, collection_id, sam).status_code == 204
    assert roles(collection_id) == {ann: "owner", sam: "removed"}
    assert page_row(sams_page) is None and authors(by_ann) == {ann_starts.elements[0]: ann}
    assert files_of(sam) == set() and queued() == keys(collection_id, *sams.files, *sam_adds.files)
    assert tail(collection_id, since) == sorted(
        [("member", sam), ("page", sams_page), ("page", by_ann)], key=str
    )

    # Deleting the removed row (so they may join again) has nothing more to take.
    since = len(feed(collection_id))
    assert leave_or_remove(client, ann, collection_id, sam).status_code == 204
    assert roles(collection_id) == {ann: "owner"}
    assert tail(collection_id, since) == [("member", sam)]


def test_a_page_they_made_together_passes_to_the_other_author_who_joined_first(client, r2):
    """'The earliest such author' is the one who joined the collection
    first, not the one whose element comes first."""
    ann, sam, lee, kim = (new_user() for _ in range(4))
    collection_id = create(client, ann)
    member(collection_id, sam, "editor", joined_ago=1 * DAY)
    member(collection_id, lee, "editor", joined_ago=2 * DAY)
    member(collection_id, kim, "editor", joined_ago=3 * DAY)  # joined first
    page_id = uuid.uuid4()
    contribute(client, r2, sam, collection_id, page_id)
    lee_adds = contribute(client, r2, lee, collection_id, page_id)  # the first other element
    kim_adds = contribute(client, r2, kim, collection_id, page_id)

    assert leave_or_remove(client, sam, collection_id, sam).status_code == 204
    assert page_row(page_id)[3] == kim
    assert authors(page_id) == {lee_adds.elements[0]: lee, kim_adds.elements[0]: kim}


def test_a_file_of_theirs_on_a_page_that_stays_is_taken_out_of_it(client, r2):
    """Sam set the backdrop of Ann's page made together and added no
    element: the file leaves with him, the page no longer names it, and it
    still saves."""
    ann, sam = new_user(), new_user()
    collection_id = create(client, ann)
    member(collection_id, sam, "editor")
    page_id = uuid.uuid4()
    ann_starts = contribute(client, r2, ann, collection_id, page_id)
    sam_sets = contribute(client, r2, sam, collection_id, page_id, photos=0, backdrop=True)
    assert page_row(page_id)[5]["memory"]["backgroundFileName"] != ""

    assert leave_or_remove(client, sam, collection_id, sam).status_code == 204
    version, _, _, author, _, doc, snapshot, stale, _ = page_row(page_id)
    assert (version, author, snapshot, stale) == (3, ann, None, True)
    assert doc["memory"]["backgroundFileName"] == ""
    assert authors(page_id) == {ann_starts.elements[0]: ann}
    assert queued() == keys(collection_id, sam_sets.backdrop) and asset(sam_sets.backdrop) is None
    assert save(client, ann, collection_id, page_id, doc, base=3, mode="together").status_code == 200


def test_purge_user_takes_their_content_from_every_collection_once(client, r2):
    """Without a collection it covers every collection; the membership is
    the caller's; a second run finds nothing to do."""
    ann, bob, sam = new_user(), new_user(), new_user()
    first, second = create(client, ann), create(client, bob)
    member(first, sam, "editor")
    member(second, sam, "editor")
    in_first = contribute(client, r2, sam, first, uuid.uuid4(), mode="own")
    in_second = contribute(client, r2, sam, second, uuid.uuid4(), mode="own")
    before = (feed(first), feed(second))

    counts = purge_user(sam)
    assert counts == dict(zero_counts(), shared_pages_deleted=2, shared_files_queued=2)
    assert count("shared_pages", "author_id = :u", u=sam) == 0 and files_of(sam) == set()
    assert queued() == keys(first, *in_first.files) | keys(second, *in_second.files)
    assert roles(first)[sam] == "editor" and roles(second)[sam] == "editor"
    after = (feed(first), feed(second))
    assert purge_user(sam) == zero_counts() and (feed(first), feed(second)) == after != before
