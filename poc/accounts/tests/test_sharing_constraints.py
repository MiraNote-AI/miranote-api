"""The sharing tables' constraints (collaboration design 4.1, api #173),
checked against real Postgres, in the style of test_constraints.py."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy.exc import IntegrityError

from tests.conftest import run_sql


def add_user(sub="apple-sub-1"):
    return run_sql(
        "INSERT INTO users (apple_sub, apple_team_id) VALUES (:sub, 'TEAMID0001') RETURNING id", sub=sub
    )[0][0]


def add_profile(user_id, name="Ann"):
    run_sql("INSERT INTO shared_profiles (user_id, display_name) VALUES (:u, :n)", u=user_id, n=name)


def add_collection(owner_id, title="Tram rides", collection_id=None):
    return run_sql(
        "INSERT INTO shared_collections (id, owner_id, title) VALUES (:c, :o, :t) RETURNING id",
        c=collection_id or uuid.uuid4(), o=owner_id, t=title,
    )[0][0]


def add_member(collection_id, user_id, role="editor"):
    run_sql(
        "INSERT INTO shared_members (collection_id, user_id, role) VALUES (:c, :u, :r)",
        c=collection_id, u=user_id, r=role,
    )


def add_link(collection_id, role="editor", created_by=None):
    return run_sql(
        "INSERT INTO shared_links (collection_id, role, created_by, expires_at) "
        "VALUES (:c, :r, :by, now() + interval '14 days') RETURNING id",
        c=collection_id, r=role, by=created_by,
    )[0][0]


def add_page(collection_id, author_id, mode="own"):
    return run_sql(
        "INSERT INTO shared_pages (id, collection_id, author_id, mode, title, memory_date, doc) "
        "VALUES (:p, :c, :a, :m, 'Tram 28', now(), CAST(:doc AS jsonb)) RETURNING id",
        p=uuid.uuid4(), c=collection_id, a=author_id, m=mode, doc='{"format": 1}',
    )[0][0]


def add_asset(collection_id, uploader_id, page_id=None, kind="photo", state="pending"):
    return run_sql(
        "INSERT INTO shared_assets (id, collection_id, page_id, uploader_id, kind, content_type, byte_size, "
        "sha256, state) VALUES (:a, :c, :p, :u, :k, 'image/jpeg', 1024, 'ab12', :s) RETURNING id",
        a=uuid.uuid4(), c=collection_id, p=page_id, u=uploader_id, k=kind, s=state,
    )[0][0]


def add_change(collection_id, seq, kind="page", ref_id=None):
    run_sql(
        "INSERT INTO shared_changes (collection_id, seq, kind, ref_id) VALUES (:c, :s, :k, :r)",
        c=collection_id, s=seq, k=kind, r=ref_id or uuid.uuid4(),
    )


def add_presence(page_id, user_id):
    run_sql(
        "INSERT INTO shared_presence (page_id, user_id, until) VALUES (:p, :u, now() + interval '1 minute')",
        p=page_id, u=user_id,
    )


def add_report(collection_id, reporter_id=None, reported_user_id=None, status="open", note=None):
    return run_sql(
        "INSERT INTO shared_reports (reporter_id, collection_id, reported_user_id, reason, note, status) "
        "VALUES (:by, :c, :about, 'spam', :note, :status) RETURNING id",
        by=reporter_id, c=collection_id, about=reported_user_id, note=note, status=status,
    )[0][0]


def add_block(blocker_id, blocked_id):
    run_sql(
        "INSERT INTO shared_blocks (blocker_id, blocked_id) VALUES (:a, :b)", a=blocker_id, b=blocked_id
    )


def count_rows(table, where="true", **params):
    return run_sql("SELECT count(*) FROM {} WHERE {}".format(table, where), **params)[0][0]


# --- Lengths -----------------------------------------------------------------


def test_display_names_are_1_to_40_characters(clean_db):
    for i, name in enumerate(["A", "A" * 40, "\u00e9" * 40]):  # characters, not bytes
        add_profile(add_user("ok-{}".format(i)), name)
    for i, name in enumerate(["", "A" * 41]):
        with pytest.raises(IntegrityError, match="ck_shared_profiles_display_name"):
            add_profile(add_user("bad-{}".format(i)), name)
    # No name only on a row that holds a suspension (migration 0007, api #178).
    with pytest.raises(IntegrityError, match="ck_shared_profiles_name_or_suspended"):
        add_profile(add_user("null"), None)
    suspended = add_user("suspended")
    run_sql("INSERT INTO shared_profiles (user_id, suspended_at) VALUES (:u, now())", u=suspended)
    with pytest.raises(IntegrityError, match="ck_shared_profiles_name_or_suspended"):
        run_sql("UPDATE shared_profiles SET suspended_at = NULL WHERE user_id = :u", u=suspended)


def test_collection_titles_are_1_to_80_characters(clean_db):
    owner = add_user()
    for title in ["A", "A" * 80, "\u00e9" * 80]:
        add_collection(owner, title)
    for title in ["", "A" * 81]:
        with pytest.raises(IntegrityError, match="ck_shared_collections_title"):
            add_collection(owner, title)
    with pytest.raises(IntegrityError, match="title"):
        add_collection(owner, None)


def test_report_notes_are_at_most_500_characters(clean_db):
    collection = add_collection(add_user())
    for note in [None, "", "A" * 500]:
        add_report(collection, note=note)
    with pytest.raises(IntegrityError, match="ck_shared_reports_note"):
        add_report(collection, note="A" * 501)


# --- Role, mode, kind, state, status -----------------------------------------


def test_member_roles_are_owner_editor_viewer_or_removed(clean_db):
    owner = add_user("owner")
    collection = add_collection(owner)
    for i, role in enumerate(["owner", "editor", "viewer", "removed"]):
        add_member(collection, add_user("m-{}".format(i)), role)
    with pytest.raises(IntegrityError, match="ck_shared_members_role"):
        add_member(collection, owner, "admin")
    # One row per person per collection.
    add_member(collection, owner, "owner")
    with pytest.raises(IntegrityError, match="shared_members_pkey"):
        add_member(collection, owner, "editor")


def test_link_roles_are_editor_or_viewer(clean_db):
    collection = add_collection(add_user())
    add_link(collection, "editor")
    add_link(collection, "viewer")
    for role in ["owner", "removed"]:
        with pytest.raises(IntegrityError, match="ck_shared_links_role"):
            add_link(collection, role)


def test_page_modes_are_own_or_together(clean_db):
    owner = add_user()
    collection = add_collection(owner)
    add_page(collection, owner, "own")
    add_page(collection, owner, "together")
    with pytest.raises(IntegrityError, match="ck_shared_pages_mode"):
        add_page(collection, owner, "shared")


def test_asset_kinds_and_states_are_checked(clean_db):
    owner = add_user()
    collection = add_collection(owner)
    for kind in ["photo", "sticker", "backdrop", "audio", "snapshot"]:
        for state in ["pending", "ready"]:
            add_asset(collection, owner, kind=kind, state=state)
    with pytest.raises(IntegrityError, match="ck_shared_assets_kind"):
        add_asset(collection, owner, kind="video")
    with pytest.raises(IntegrityError, match="ck_shared_assets_state"):
        add_asset(collection, owner, state="deleted")


def test_change_kinds_are_checked_and_each_number_is_used_once_per_collection(clean_db):
    owner = add_user()
    first, second = add_collection(owner), add_collection(owner)
    for seq, kind in enumerate(["collection", "member", "page"], start=1):
        add_change(first, seq, kind)
    with pytest.raises(IntegrityError, match="ck_shared_changes_kind"):
        add_change(first, 4, "link")
    with pytest.raises(IntegrityError, match="shared_changes_pkey"):
        add_change(first, 3)
    add_change(second, 3)  # numbers are per collection


def test_report_statuses_are_open_actioned_or_dismissed(clean_db):
    collection = add_collection(add_user())
    for status in ["open", "actioned", "dismissed"]:
        add_report(collection, status=status)
    with pytest.raises(IntegrityError, match="ck_shared_reports_status"):
        add_report(collection, status="closed")


# --- Ids and defaults --------------------------------------------------------


def test_client_made_ids_are_required_and_server_made_ones_are_generated(clean_db):
    owner = add_user()
    # Collections, pages and files get their ids from the app.
    with pytest.raises(IntegrityError, match='"id"'):
        run_sql("INSERT INTO shared_collections (owner_id, title) VALUES (:o, 't')", o=owner)
    collection = add_collection(owner)
    assert run_sql("SELECT seq FROM shared_collections") == [(0,)]
    page = add_page(collection, owner)
    assert run_sql("SELECT version, snapshot_stale FROM shared_pages") == [(1, False)]
    add_asset(collection, owner, page_id=page)
    assert run_sql("SELECT state FROM shared_assets") == [("pending",)]
    # Links and reports get theirs from the server.
    assert isinstance(add_link(collection), uuid.UUID)
    assert run_sql("SELECT join_count FROM shared_links") == [(0,)]
    assert isinstance(add_report(collection), uuid.UUID)
    assert run_sql("SELECT status FROM shared_reports") == [("open",)]


def test_a_file_can_be_registered_before_its_page_exists(clean_db):
    # Route 17 registers files before the page save that uses them.
    owner = add_user()
    add_asset(add_collection(owner), owner, page_id=uuid.uuid4())


# --- Foreign keys --------------------------------------------------------------


def test_a_member_needs_an_existing_user_and_collection(clean_db):
    user = add_user()
    collection = add_collection(user)
    with pytest.raises(IntegrityError, match="shared_members_collection_id_fkey"):
        add_member(uuid.uuid4(), user)
    with pytest.raises(IntegrityError, match="shared_members_user_id_fkey"):
        add_member(collection, uuid.uuid4())
    add_member(collection, user)


def test_everything_inside_a_collection_needs_the_collection(clean_db):
    user = add_user()
    missing = uuid.uuid4()
    with pytest.raises(IntegrityError, match="shared_links_collection_id_fkey"):
        add_link(missing)
    with pytest.raises(IntegrityError, match="shared_pages_collection_id_fkey"):
        add_page(missing, user)
    with pytest.raises(IntegrityError, match="shared_assets_collection_id_fkey"):
        add_asset(missing, user)
    with pytest.raises(IntegrityError, match="shared_changes_collection_id_fkey"):
        add_change(missing, 1)
    with pytest.raises(IntegrityError, match="shared_presence_page_id_fkey"):
        add_presence(uuid.uuid4(), user)


def test_deleting_a_collection_cascades_to_everything_inside_it(clean_db):
    owner, editor = add_user("owner"), add_user("editor")
    gone, kept = add_collection(owner, "Gone"), add_collection(owner, "Kept")
    for collection in (gone, kept):
        add_member(collection, owner, "owner")
        add_member(collection, editor, "editor")
        add_link(collection, "editor", created_by=owner)
        page = add_page(collection, editor, "together")
        add_asset(collection, editor, page_id=page)
        add_change(collection, 1, "page", page)
        add_presence(page, owner)
        add_report(collection, reporter_id=owner, reported_user_id=editor)
    add_profile(owner)

    run_sql("DELETE FROM shared_collections WHERE id = :c", c=gone)

    for table in ("shared_members", "shared_links", "shared_pages", "shared_assets", "shared_changes"):
        assert count_rows(table, "collection_id = :c", c=gone) == 0, table
        assert count_rows(table, "collection_id = :c", c=kept) > 0, table
    assert count_rows("shared_presence") == 1  # the kept collection's page only
    # Reports outlive the collection (kept a year, design 9.4); people stay.
    assert count_rows("shared_reports", "collection_id = :c", c=gone) == 1
    assert count_rows("users") == 2 and count_rows("shared_profiles") == 1


def test_deleting_a_user_takes_their_profile_memberships_blocks_and_presence(clean_db):
    owner, leaver = add_user("owner"), add_user("leaver")
    collection = add_collection(owner)
    add_member(collection, owner, "owner")
    add_member(collection, leaver, "editor")
    add_profile(owner, "Ann")
    add_profile(leaver, "Sam")
    add_block(leaver, owner)
    add_block(owner, leaver)
    link = add_link(collection, "viewer", created_by=leaver)
    page = add_page(collection, owner, "together")
    add_presence(page, leaver)
    add_presence(page, owner)
    by_leaver = add_report(collection, reporter_id=leaver, reported_user_id=owner)
    about_leaver = add_report(collection, reporter_id=owner, reported_user_id=leaver)

    run_sql("DELETE FROM users WHERE id = :u", u=leaver)

    assert run_sql("SELECT user_id FROM shared_members") == [(owner,)]
    assert run_sql("SELECT user_id FROM shared_profiles") == [(owner,)]
    assert count_rows("shared_blocks") == 0  # both ways
    assert run_sql("SELECT user_id FROM shared_presence") == [(owner,)]
    # Links outlive their maker; reports keep the report without the person.
    assert run_sql("SELECT id, created_by FROM shared_links") == [(link, None)]
    reports = dict((r[0], r[1:]) for r in run_sql("SELECT id, reporter_id, reported_user_id FROM shared_reports"))
    assert reports == {by_leaver: (None, owner), about_leaver: (owner, None)}
    assert count_rows("shared_pages") == 1 and count_rows("shared_collections") == 1


@pytest.mark.parametrize("holds", ["owner_id", "author_id", "uploader_id"])
def test_a_user_who_owns_a_collection_or_wrote_a_page_or_file_is_not_deleted_by_cascade(clean_db, holds):
    # No cascade from these three (api #173): the sharing purge (api #177)
    # passes the collection on and deletes the pages and files first. A plain
    # delete fails rather than take them from the other members.
    owner, member = add_user("owner"), add_user("member")
    collection = add_collection(owner)
    if holds == "author_id":
        add_page(collection, member)
    elif holds == "uploader_id":
        add_asset(collection, member)
    target = owner if holds == "owner_id" else member
    fkey = {
        "owner_id": "shared_collections_owner_id_fkey",
        "author_id": "shared_pages_author_id_fkey",
        "uploader_id": "shared_assets_uploader_id_fkey",
    }[holds]
    with pytest.raises(IntegrityError, match=fkey):
        run_sql("DELETE FROM users WHERE id = :u", u=target)
    assert count_rows("users") == 2
