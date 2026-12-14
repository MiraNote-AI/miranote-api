"""Shared collections, members, invite links and join (collaboration v0,
api #174; design 1.1-1.3, 3, 6.2 routes 1-4 and 6-12, 6.3, 6.5), against
a real Postgres.

Tokens are built here from the design's format (6.3), not with
sharing.py, so a change to the format fails these tests. sharing is
imported only where a test needs it, so on a branch without it each test
fails on its own."""

from __future__ import annotations

import asyncio
import base64
import datetime as dt
import hashlib
import hmac
import io
import json
import logging
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.pool import NullPool

import db
import main
from tests.conftest import SHARE_LINK_KEY, TEST_URL, run_sql
from tests.test_usage import new_user

URL_PREFIX = "https://share.miranote.app/s/"
NOT_FOUND = {"reason": "not_found", "detail": "Not found."}
GONE_DETAIL = "This link no longer works."
ROLES = ("owner", "editor", "viewer", "removed", "stranger")


def gone(reason):
    return {"reason": reason, "detail": GONE_DETAIL}


@pytest.fixture
def client(clean_db):
    with TestClient(main.app) as c:
        yield c


def auth(user_id):
    return {"Authorization": "Bearer " + main.app.state.signer.issue(user_id, dt.datetime.now(dt.timezone.utc))}


def b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def token_for(link_id, key=SHARE_LINK_KEY):
    """Design 6.3: base64url(link_id[16] || HMAC-SHA256(key, link_id)[:16])."""
    raw_id = uuid.UUID(str(link_id)).bytes
    return b64url(raw_id + hmac.new(key.encode(), raw_id, hashlib.sha256).digest()[:16])


def reason(r):
    return r.json().get("reason")


# --- set-up -------------------------------------------------------------------


def set_name(client, user, name="Ann"):
    r = client.put("/shared/profile", headers=auth(user), json={"display_name": name})
    assert r.status_code == 200, r.text


def create(client, owner, title="Lisbon, May", collection_id=None):
    collection_id = collection_id or uuid.uuid4()
    r = client.put("/shared/collections/{}".format(collection_id), headers=auth(owner), json={"title": title})
    assert r.status_code == 201, r.text
    return collection_id


def add_row(collection_id, user, role):
    run_sql(
        "INSERT INTO shared_members (collection_id, user_id, role) VALUES (:c, :u, :r)",
        c=collection_id, u=user, r=role,
    )


def add_link_row(collection_id, role="editor", expires=dt.timedelta(days=14)):
    return run_sql(
        "INSERT INTO shared_links (collection_id, role, expires_at) "
        "VALUES (:c, :r, now() + CAST(:e AS interval)) RETURNING id",
        c=collection_id, r=role, e=expires,
    )[0][0]


def add_named_user(client, name="Sam"):
    user = new_user()
    set_name(client, user, name)
    return user


def party(client):
    """A collection with one user per role of design 3 (each with a display
    name), `target`, an editor the member routes act on, and a live editor
    link."""
    users = {name: new_user() for name in ROLES + ("target",)}
    for name, user in users.items():
        set_name(client, user, name.title())
    collection_id = create(client, users["owner"])
    for name, role in (("editor", "editor"), ("viewer", "viewer"), ("removed", "removed"), ("target", "editor")):
        add_row(collection_id, users[name], role)
    return collection_id, users, add_link_row(collection_id)


def path(collection_id, *rest):
    return "/".join(("/shared/collections/{}".format(collection_id),) + tuple(str(p) for p in rest))


def get_link(client, user, collection_id, role="editor", reset=False):
    return client.post(path(collection_id, "links"), headers=auth(user), json={"role": role, "reset": reset})


def preview(client, token, user=None):
    return client.get("/shared/links/" + token, headers=auth(user) if user else {})


def join(client, user, token, body=None):
    return client.post("/shared/links/{}/join".format(token), headers=auth(user), json=body)


def roles(collection_id):
    rows = run_sql("SELECT user_id, role FROM shared_members WHERE collection_id = :c", c=collection_id)
    return {user: role for user, role in rows}


def feed(collection_id):
    return [
        tuple(row)
        for row in run_sql(
            "SELECT seq, kind, ref_id FROM shared_changes WHERE collection_id = :c ORDER BY seq", c=collection_id
        )
    ]


def seq_of(collection_id):
    rows = run_sql("SELECT seq FROM shared_collections WHERE id = :c", c=collection_id)
    return rows[0][0] if rows else None


def link_rows(collection_id):
    return sorted(
        tuple(row)
        for row in run_sql(
            "SELECT id, role, revoked_at IS NOT NULL FROM shared_links WHERE collection_id = :c", c=collection_id
        )
    )


def live_links(collection_id, role="editor"):
    return [
        row[0]
        for row in run_sql(
            "SELECT id FROM shared_links WHERE collection_id = :c AND role = :r AND revoked_at IS NULL "
            "AND expires_at > now()",
            c=collection_id, r=role,
        )
    ]


def state(collection_id):
    """Everything a refused request must leave as it was."""
    return (
        seq_of(collection_id),
        roles(collection_id),
        link_rows(collection_id),
        run_sql("SELECT owner_id, title FROM shared_collections WHERE id = :c", c=collection_id),
        feed(collection_id),
    )


# --- design 3: the rights table --------------------------------------------------

# One row per line of design 3's table: (action, owner, editor, viewer).
DESIGN_3 = [
    ("view", True, True, True),  # see pages, play voice clips
    ("add_page", True, True, False),  # add pages, start together pages
    ("edit_own_pages", True, True, False),  # edit or delete their own pages (a viewer has none)
    ("edit_together_pages", True, True, False),
    ("delete_any_page", True, False, False),
    ("share_link", True, True, False),  # share the existing editor / viewer link
    ("reset_link", True, False, False),  # reset (revoke) a link
    ("manage_members", True, False, False),  # change roles, remove someone
    ("rename", True, False, False),  # rename, set cover
    ("delete_collection", True, False, False),
    ("transfer", True, False, False),  # the owner's way to leave
    ("leave", False, True, True),  # the owner: after naming a new owner (409 owner_must_transfer)
    ("report", True, True, True),  # report, block
]


def test_the_rights_table_in_code_is_design_3():
    import sharing

    assert set(sharing.RIGHTS) == {"owner", "editor", "viewer"}
    assert set().union(*sharing.RIGHTS.values()) == {row[0] for row in DESIGN_3}
    for action, *allowed in DESIGN_3:
        for role, ok in zip(("owner", "editor", "viewer"), allowed):
            assert (action in sharing.RIGHTS[role]) == ok, (action, role)


def act(client, action, collection_id, users, link_id, actor):
    """One request of `actor` per route; member routes act on `target`."""
    headers = auth(users[actor])
    target = str(users["target"])
    if action == "rename":
        return client.put(path(collection_id), headers=headers, json={"title": "Porto, June"})
    if action == "delete":
        return client.delete(path(collection_id), headers=headers)
    if action == "change_role":
        return client.patch(path(collection_id, "members", target), headers=headers, json={"role": "viewer"})
    if action == "remove":
        return client.delete(path(collection_id, "members", target), headers=headers)
    if action == "leave":
        return client.delete(path(collection_id, "members", users[actor]), headers=headers)
    if action == "transfer":
        return client.post(path(collection_id, "owner"), headers=headers, json={"user_id": target})
    if action == "share_editor_link":
        return get_link(client, users[actor], collection_id, "editor")
    if action == "share_viewer_link":
        return get_link(client, users[actor], collection_id, "viewer")
    if action == "reset_link":
        return get_link(client, users[actor], collection_id, "editor", reset=True)
    if action == "revoke_link":
        return client.delete(path(collection_id, "links", link_id), headers=headers)
    raise AssertionError(action)


# Route -> (roles allowed by design 3, success status).
ALLOWED = {
    "rename": ({"owner"}, 200),  # rename, set cover
    "delete": ({"owner"}, 204),  # delete the collection
    "change_role": ({"owner"}, 200),  # change roles, remove someone
    "remove": ({"owner"}, 204),
    "transfer": ({"owner"}, 200),  # leave: the owner names a new owner
    "share_editor_link": ({"owner", "editor"}, 200),  # share the existing link (Q5)
    "share_viewer_link": ({"owner", "editor"}, 200),
    "reset_link": ({"owner"}, 200),  # reset (revoke) a link
    "revoke_link": ({"owner"}, 204),
    "leave": ({"editor", "viewer"}, 204),
}


def check_effect(action, collection_id, users, link_id, actor, r):
    now_roles = roles(collection_id)
    target = users["target"]
    if action == "rename":
        assert r.json()["title"] == "Porto, June"
        assert run_sql("SELECT title FROM shared_collections WHERE id = :c", c=collection_id)[0][0] == "Porto, June"
    elif action == "delete":
        assert seq_of(collection_id) is None and now_roles == {}
    elif action == "change_role":
        assert now_roles[target] == "viewer" and r.json()["role"] == "viewer"
    elif action == "remove":
        assert now_roles[target] == "removed"
    elif action == "transfer":
        assert now_roles[target] == "owner" and now_roles[users["owner"]] == "editor"
        assert run_sql("SELECT owner_id FROM shared_collections WHERE id = :c", c=collection_id)[0][0] == target
    elif action == "share_editor_link":
        assert r.json()["link_id"] == str(link_id)  # the existing live link
        assert r.json()["url"] == URL_PREFIX + token_for(link_id)
    elif action == "share_viewer_link":
        assert r.json()["role"] == "viewer" and live_links(collection_id, "viewer") == [uuid.UUID(r.json()["link_id"])]
    elif action == "reset_link":
        assert r.json()["link_id"] != str(link_id)
        assert live_links(collection_id) == [uuid.UUID(r.json()["link_id"])]
    elif action == "revoke_link":
        assert live_links(collection_id) == []
    elif action == "leave":
        assert users[actor] not in now_roles
    else:
        raise AssertionError(action)


@pytest.mark.parametrize("actor", ROLES)
@pytest.mark.parametrize("action", sorted(ALLOWED))
def test_every_route_allows_and_refuses_each_role_as_design_3_says(client, action, actor):
    collection_id, users, link_id = party(client)
    before = state(collection_id)
    r = act(client, action, collection_id, users, link_id, actor)
    allowed, status = ALLOWED[action]
    if actor in allowed:
        assert r.status_code == status, r.text
        check_effect(action, collection_id, users, link_id, actor, r)
        return
    if actor in ("removed", "stranger"):
        expected = (403, "not_member")
    elif action == "leave":  # the owner
        expected = (409, "owner_must_transfer")
    else:
        expected = (403, "forbidden_role")
    assert (r.status_code, reason(r)) == expected, r.text
    assert set(r.json()) == {"reason", "detail"}
    assert state(collection_id) == before


@pytest.mark.parametrize("actor,member", [
    ("owner", True), ("editor", True), ("viewer", True), ("removed", False), ("stranger", False), (None, False),
])
def test_the_preview_says_whether_the_caller_is_a_member(client, actor, member):
    collection_id, users, link_id = party(client)
    r = preview(client, token_for(link_id), users[actor] if actor else None)
    assert r.status_code == 200, r.text
    assert r.json()["member"] is member


@pytest.mark.parametrize("actor,status,answer", [
    ("owner", 200, "owner"),
    ("editor", 200, "editor"),
    ("viewer", 200, "viewer"),  # stays a viewer, whatever the link's role
    ("removed", 403, "cannot_join"),
    ("stranger", 200, "editor"),
])
def test_join_by_each_role(client, actor, status, answer):
    collection_id, users, link_id = party(client)
    r = join(client, users[actor], token_for(link_id))
    assert r.status_code == status, r.text
    if status == 200:
        assert r.json() == {"collection_id": str(collection_id), "role": answer}
        assert roles(collection_id)[users[actor]] == answer
    else:
        assert reason(r) == answer


# --- 404, 401 and the error shape ---------------------------------------------------


def test_an_unknown_collection_is_404_on_every_route(client):
    user = add_named_user(client)
    other = uuid.uuid4()
    unknown = uuid.uuid4()
    h = auth(user)
    answers = [
        client.delete(path(unknown), headers=h),
        client.patch(path(unknown, "members", other), headers=h, json={"role": "viewer"}),
        client.delete(path(unknown, "members", other), headers=h),
        client.delete(path(unknown, "members", user), headers=h),
        client.post(path(unknown, "owner"), headers=h, json={"user_id": str(other)}),
        client.post(path(unknown, "links"), headers=h, json={"role": "editor"}),
        client.delete(path(unknown, "links", other), headers=h),
    ]
    assert [(r.status_code, r.json()) for r in answers] == [(404, NOT_FOUND)] * 7
    # A PUT of an unknown id creates it: that is route 3's job.


def test_a_member_or_link_the_caller_cannot_see_is_404(client):
    collection_id, users, link_id = party(client)
    other_collection = create(client, users["stranger"])
    foreign_link = add_link_row(other_collection)
    nobody = new_user()
    h = auth(users["owner"])
    answers = [
        client.patch(path(collection_id, "members", nobody), headers=h, json={"role": "viewer"}),
        client.delete(path(collection_id, "members", nobody), headers=h),
        client.post(path(collection_id, "owner"), headers=h, json={"user_id": str(nobody)}),
        client.delete(path(collection_id, "links", foreign_link), headers=h),
        client.delete(path(collection_id, "links", uuid.uuid4()), headers=h),
        # The stranger owns that collection; not this one.
        client.patch(path(collection_id, "members", users["stranger"]), headers=h, json={"role": "viewer"}),
    ]
    assert [(r.status_code, r.json()) for r in answers] == [(404, NOT_FOUND)] * 6
    assert live_links(other_collection) == [foreign_link]


def test_every_route_but_the_preview_needs_a_signed_in_user(client):
    collection_id, users, link_id = party(client)
    token = token_for(link_id)
    deleting = new_user(deleting=True)
    calls = [
        ("GET", "/shared/profile", None),
        ("PUT", "/shared/profile", {"display_name": "Ann"}),
        ("PUT", path(collection_id), {"title": "x"}),
        ("DELETE", path(collection_id), None),
        ("PATCH", path(collection_id, "members", users["target"]), {"role": "viewer"}),
        ("DELETE", path(collection_id, "members", users["target"]), None),
        ("POST", path(collection_id, "owner"), {"user_id": str(users["target"])}),
        ("POST", path(collection_id, "links"), {"role": "editor"}),
        ("DELETE", path(collection_id, "links", link_id), None),
        ("POST", "/shared/links/{}/join".format(token), None),
    ]
    for method, url, body in calls:
        assert client.request(method, url, json=body).status_code == 401, url
        r = client.request(method, url, json=body, headers=auth(deleting))
        assert r.status_code == 401, url
    assert preview(client, token).status_code == 200


def test_a_body_or_id_that_does_not_parse_answers_the_same_shape_without_echoing_it(client):
    collection_id, users, _ = party(client)
    r = client.post(path(collection_id, "owner"), headers=auth(users["owner"]), json={"user_id": "not-a-uuid-xyzzy"})
    assert r.status_code == 422
    assert r.json() == {"reason": "invalid_request", "detail": "body.user_id: uuid_parsing"}
    assert "xyzzy" not in r.text
    r = client.delete("/shared/collections/nope", headers=auth(users["owner"]))
    assert r.status_code == 422 and reason(r) == "invalid_request"
    # Other routes keep FastAPI's own answer.
    r = client.post("/auth/apple", json={})
    assert r.status_code == 422 and isinstance(r.json()["detail"], list)


# --- 1, 2: the display name ---------------------------------------------------------


def test_the_display_name_is_null_until_set_then_trimmed(client):
    user = new_user()
    r = client.get("/shared/profile", headers=auth(user))
    assert r.status_code == 200 and r.json() == {"display_name": None}
    r = client.put("/shared/profile", headers=auth(user), json={"display_name": "  Ann  "})
    assert r.status_code == 200 and r.json() == {"display_name": "Ann"}
    assert client.get("/shared/profile", headers=auth(user)).json() == {"display_name": "Ann"}
    assert client.put("/shared/profile", headers=auth(user), json={"display_name": "Ann B."}).json() == {
        "display_name": "Ann B."
    }
    assert run_sql("SELECT display_name FROM shared_profiles WHERE user_id = :u", u=user) == [("Ann B.",)]


@pytest.mark.parametrize("name", ["A", "\u00e9" * 40, " " + "x" * 40 + " "])
def test_a_display_name_of_1_to_40_characters_is_accepted(client, name):
    r = client.put("/shared/profile", headers=auth(new_user()), json={"display_name": name})
    assert r.status_code == 200 and r.json() == {"display_name": name.strip()}


@pytest.mark.parametrize("name", ["", "   ", "x" * 41, "\u00e9" * 41, "Ann\nB", "Ann\x00", 5, None, ["Ann"]])
def test_a_bad_display_name_is_422_invalid_name(client, name):
    user = new_user()
    r = client.put("/shared/profile", headers=auth(user), json={"display_name": name})
    assert r.status_code == 422 and reason(r) == "invalid_name"
    assert run_sql("SELECT count(*) FROM shared_profiles")[0][0] == 0


# --- 3, 4: collections ---------------------------------------------------------------


def test_creating_a_collection_makes_the_caller_its_owner(client):
    owner = add_named_user(client)
    collection_id = uuid.uuid4()
    r = client.put(path(collection_id), headers=auth(owner), json={"title": "  Lisbon, May "})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["id"] == str(collection_id) and body["title"] == "Lisbon, May"
    assert body["owner_id"] == str(owner) and body["seq"] == 2
    assert roles(collection_id) == {owner: "owner"}
    # The same PUT again (a retry) is a rename to the same title: no change.
    r = client.put(path(collection_id), headers=auth(owner), json={"title": "Lisbon, May"})
    assert r.status_code == 200 and r.json()["seq"] == 2
    assert len(feed(collection_id)) == 2


def test_rename_is_200_for_the_owner(client):
    owner = add_named_user(client)
    collection_id = create(client, owner)
    r = client.put(path(collection_id), headers=auth(owner), json={"title": "Porto"})
    assert r.status_code == 200 and r.json()["title"] == "Porto" and r.json()["seq"] == 3


@pytest.mark.parametrize("title", ["", "   ", "x" * 81, "\u00e9" * 81, "a\tb", 7, None])
def test_a_bad_title_is_422_invalid_title(client, title):
    owner = add_named_user(client)
    r = client.put(path(uuid.uuid4()), headers=auth(owner), json={"title": title})
    assert r.status_code == 422 and reason(r) == "invalid_title"
    assert run_sql("SELECT count(*) FROM shared_collections")[0][0] == 0


def test_a_title_of_80_characters_is_accepted(client):
    owner = add_named_user(client)
    collection_id = create(client, owner, title="\u00e9" * 80)
    assert run_sql("SELECT char_length(title) FROM shared_collections WHERE id = :c", c=collection_id) == [(80,)]


def test_50_owned_collections_is_the_limit(client):
    owner = add_named_user(client)
    run_sql(
        "INSERT INTO shared_collections (id, owner_id, title) "
        "SELECT gen_random_uuid(), CAST(:u AS uuid), 'c' || g FROM generate_series(1, 49) g", u=owner,
    )
    # Memberships as an editor do not count as owned.
    other = create(client, add_named_user(client, "Bo"))
    add_row(other, owner, "editor")
    fiftieth = create(client, owner)
    r = client.put(path(uuid.uuid4()), headers=auth(owner), json={"title": "One more"})
    assert r.status_code == 409 and reason(r) == "collection_limit"
    assert run_sql("SELECT count(*) FROM shared_collections WHERE owner_id = :u", u=owner) == [(50,)]
    # Renaming one of the 50 still works.
    assert client.put(path(fiftieth), headers=auth(owner), json={"title": "Renamed"}).status_code == 200


def test_deleting_a_collection_queues_its_files_and_takes_everything_in_it(client):
    collection_id, users, link_id = party(client)
    other = create(client, users["stranger"])
    asset_ids = []
    uploads = ((collection_id, users["editor"]), (collection_id, users["owner"]), (other, users["stranger"]))
    for target, uploader in uploads:
        asset_ids.append(run_sql(
            "INSERT INTO shared_assets (id, collection_id, uploader_id, kind, content_type, byte_size, sha256) "
            "VALUES (gen_random_uuid(), :c, :u, 'photo', 'image/jpeg', 10, 'ab') RETURNING id",
            c=target, u=uploader,
        )[0][0])
    # A key already queued (a retried delete, say) is not an error.
    run_sql("INSERT INTO shared_asset_deletions (r2_key) VALUES (:k)", k="c/{}/{}".format(collection_id, asset_ids[0]))

    r = client.delete(path(collection_id), headers=auth(users["owner"]))
    assert r.status_code == 204, r.text
    queued = {row[0] for row in run_sql("SELECT r2_key FROM shared_asset_deletions")}
    assert queued == {"c/{}/{}".format(collection_id, a) for a in asset_ids[:2]}
    for table in ("shared_members", "shared_links", "shared_assets", "shared_changes"):
        assert run_sql("SELECT count(*) FROM {} WHERE collection_id = :c".format(table), c=collection_id) == [(0,)]
    assert seq_of(collection_id) is None
    # The other collection is untouched; a second delete finds nothing.
    assert run_sql("SELECT count(*) FROM shared_assets WHERE collection_id = :c", c=other) == [(1,)]
    assert client.delete(path(collection_id), headers=auth(users["owner"])).json() == NOT_FOUND
    # Its link now says the collection was deleted.
    assert preview(client, token_for(link_id)).json() == gone("collection_deleted")


def test_a_refused_delete_queues_nothing(client):
    collection_id, users, _ = party(client)
    run_sql(
        "INSERT INTO shared_assets (id, collection_id, uploader_id, kind, content_type, byte_size, sha256) "
        "VALUES (gen_random_uuid(), :c, :u, 'photo', 'image/jpeg', 10, 'ab')",
        c=collection_id, u=users["editor"],
    )
    assert client.delete(path(collection_id), headers=auth(users["editor"])).status_code == 403
    assert run_sql("SELECT count(*) FROM shared_asset_deletions") == [(0,)]
    assert run_sql("SELECT count(*) FROM shared_assets") == [(1,)]


# --- 6, 7, 8: members ----------------------------------------------------------------


def test_the_owner_changes_a_role_and_gets_the_member_back(client):
    collection_id, users, _ = party(client)
    url = path(collection_id, "members", users["editor"])
    r = client.patch(url, headers=auth(users["owner"]), json={"role": "viewer"})
    assert r.status_code == 200
    body = r.json()
    assert body["user_id"] == str(users["editor"]) and body["role"] == "viewer" and body["display_name"] == "Editor"
    assert body["joined_at"]
    # Same role again: 200, no change logged.
    seq = seq_of(collection_id)
    again = client.patch(url, headers=auth(users["owner"]), json={"role": "viewer"})
    assert again.status_code == 200 and seq_of(collection_id) == seq


@pytest.mark.parametrize("role", ["owner", "removed", "admin", None, 1])
def test_a_role_other_than_editor_or_viewer_is_422_invalid_role(client, role):
    collection_id, users, _ = party(client)
    r = client.patch(path(collection_id, "members", users["editor"]), headers=auth(users["owner"]), json={"role": role})
    assert r.status_code == 422 and reason(r) == "invalid_role"
    r = client.post(path(collection_id, "links"), headers=auth(users["owner"]), json={"role": role})
    assert r.status_code == 422 and reason(r) == "invalid_role"


def test_the_owner_cannot_change_their_own_role_or_leave(client):
    collection_id, users, _ = party(client)
    owner = users["owner"]
    r = client.patch(path(collection_id, "members", owner), headers=auth(owner), json={"role": "editor"})
    assert r.status_code == 409 and reason(r) == "owner_must_transfer"
    r = client.delete(path(collection_id, "members", owner), headers=auth(owner))
    assert r.status_code == 409 and reason(r) == "owner_must_transfer"
    assert roles(collection_id)[owner] == "owner"


def test_a_removed_member_cannot_join_until_the_owner_deletes_their_row(client):
    collection_id, users, link_id = party(client)
    owner, target = users["owner"], users["target"]
    assert client.delete(path(collection_id, "members", target), headers=auth(owner)).status_code == 204
    assert roles(collection_id)[target] == "removed"
    r = join(client, target, token_for(link_id))
    assert r.status_code == 403 and reason(r) == "cannot_join"
    # The removed member has no rights left.
    r = get_link(client, target, collection_id)
    assert r.status_code == 403 and reason(r) == "not_member"
    # A delete of the removed row allows them again.
    assert client.delete(path(collection_id, "members", target), headers=auth(owner)).status_code == 204
    assert target not in roles(collection_id)
    r = join(client, target, token_for(link_id))
    assert r.status_code == 200 and r.json()["role"] == "editor"


def test_the_owner_can_patch_a_removed_member_back_in(client):
    collection_id, users, link_id = party(client)
    owner, target = users["owner"], users["target"]
    client.delete(path(collection_id, "members", target), headers=auth(owner))
    r = client.patch(path(collection_id, "members", target), headers=auth(owner), json={"role": "viewer"})
    assert r.status_code == 200 and r.json()["role"] == "viewer"
    assert join(client, target, token_for(link_id)).json()["role"] == "viewer"


def test_patching_a_removed_member_back_in_respects_the_member_limit(client):
    collection_id, users, _ = party(client)  # owner, editor, viewer, target: 4 members, 1 removed
    for _ in range(6):
        add_row(collection_id, new_user(), "viewer")
    url = path(collection_id, "members", users["removed"])
    r = client.patch(url, headers=auth(users["owner"]), json={"role": "viewer"})
    assert r.status_code == 409 and reason(r) == "collection_full"
    assert roles(collection_id)[users["removed"]] == "removed"


def test_leaving_ends_the_membership_and_the_member_can_join_again(client):
    collection_id, users, link_id = party(client)
    viewer = users["viewer"]
    assert client.delete(path(collection_id, "members", viewer), headers=auth(viewer)).status_code == 204
    assert viewer not in roles(collection_id)
    r = client.delete(path(collection_id, "members", viewer), headers=auth(viewer))
    assert r.status_code == 403 and reason(r) == "not_member"
    assert join(client, viewer, token_for(link_id)).json()["role"] == "editor"


def test_ownership_passes_to_an_editor_who_then_holds_every_owner_right(client):
    collection_id, users, _ = party(client)
    owner, editor = users["owner"], users["editor"]
    r = client.post(path(collection_id, "owner"), headers=auth(owner), json={"user_id": str(editor)})
    assert r.status_code == 200
    assert r.json() == {"collection_id": str(collection_id), "owner_id": str(editor), "role": "editor"}
    assert roles(collection_id)[owner] == "editor" and roles(collection_id)[editor] == "owner"
    # The old owner can now leave; the new one renames.
    assert client.delete(path(collection_id, "members", owner), headers=auth(owner)).status_code == 204
    assert client.put(path(collection_id), headers=auth(editor), json={"title": "Ours"}).status_code == 200
    assert client.put(path(collection_id), headers=auth(owner), json={"title": "Mine"}).json()["reason"] == "not_member"


@pytest.mark.parametrize("who", ["viewer", "removed", "owner"])
def test_ownership_passes_only_to_an_editor(client, who):
    collection_id, users, _ = party(client)
    r = client.post(path(collection_id, "owner"), headers=auth(users["owner"]), json={"user_id": str(users[who])})
    assert r.status_code == 409 and reason(r) == "not_an_editor"
    assert roles(collection_id)[users["owner"]] == "owner"


def test_ownership_does_not_pass_to_an_editor_at_the_owned_limit(client):
    collection_id, users, _ = party(client)
    run_sql(
        "INSERT INTO shared_collections (id, owner_id, title) "
        "SELECT gen_random_uuid(), CAST(:u AS uuid), 'c' || g FROM generate_series(1, 50) g", u=users["editor"],
    )
    r = client.post(path(collection_id, "owner"), headers=auth(users["owner"]), json={"user_id": str(users["editor"])})
    assert r.status_code == 409 and reason(r) == "collection_limit"


# --- 9, 10: links --------------------------------------------------------------------


def test_a_link_is_made_once_per_role_and_lasts_14_days(client):
    owner = add_named_user(client)
    collection_id = create(client, owner)
    r = get_link(client, owner, collection_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"link_id", "role", "url", "expires_at"} and body["role"] == "editor"
    token = body["url"][len(URL_PREFIX):]
    assert body["url"].startswith(URL_PREFIX) and token == token_for(body["link_id"])
    assert len(token) == 43
    row = run_sql(
        "SELECT created_by, expires_at - created_at, expires_at FROM shared_links WHERE id = :l", l=body["link_id"]
    )[0]
    assert row[0] == owner and row[1] == dt.timedelta(days=14)
    assert dt.datetime.fromisoformat(body["expires_at"]) == row[2]
    # Again: the same link. The viewer link is another one.
    assert get_link(client, owner, collection_id).json() == body
    viewer_link = get_link(client, owner, collection_id, "viewer").json()
    assert viewer_link["link_id"] != body["link_id"] and viewer_link["role"] == "viewer"
    assert len(link_rows(collection_id)) == 2


def test_nothing_secret_is_stored_for_a_link(client):
    owner = add_named_user(client)
    collection_id = create(client, owner)
    body = get_link(client, owner, collection_id).json()
    token = token_for(body["link_id"])
    mac = base64.urlsafe_b64decode(token + "=")[16:]
    stored = run_sql("SELECT row_to_json(l)::text FROM shared_links l")[0][0]
    for secret in (token, token[22:], mac.hex(), b64url(mac)):
        assert secret not in stored


def test_an_expired_or_revoked_link_is_replaced_by_a_new_one(client):
    owner = add_named_user(client)
    collection_id = create(client, owner)
    expired = add_link_row(collection_id, expires=-dt.timedelta(seconds=1))
    first = get_link(client, owner, collection_id).json()["link_id"]
    assert first != str(expired)
    client.delete(path(collection_id, "links", first), headers=auth(owner))
    second = get_link(client, owner, collection_id).json()["link_id"]
    assert second not in (first, str(expired))
    assert live_links(collection_id) == [uuid.UUID(second)]


def test_reset_revokes_the_live_link_and_makes_a_new_one(client):
    collection_id, users, link_id = party(client)
    owner = users["owner"]
    r = get_link(client, owner, collection_id, reset=True)
    assert r.status_code == 200
    new_id = r.json()["link_id"]
    assert new_id != str(link_id) and live_links(collection_id) == [uuid.UUID(new_id)]
    assert preview(client, token_for(link_id)).json() == gone("link_revoked")
    assert join(client, users["stranger"], token_for(link_id)).json() == gone("link_revoked")
    assert join(client, users["stranger"], token_for(new_id)).status_code == 200
    # The editor gets the new link back.
    assert get_link(client, users["editor"], collection_id).json()["link_id"] == new_id


def test_revoking_a_link_twice_is_204_both_times(client):
    collection_id, users, link_id = party(client)
    for _ in range(2):
        assert client.delete(path(collection_id, "links", link_id), headers=auth(users["owner"])).status_code == 204
    assert preview(client, token_for(link_id)).json() == gone("link_revoked")


# --- 11: the preview, and tokens ----------------------------------------------------------


def test_the_preview_answers_the_collection_without_auth(client):
    collection_id, users, link_id = party(client)
    for _ in range(2):
        run_sql(
            "INSERT INTO shared_pages (id, collection_id, author_id, mode, title, memory_date, doc) "
            "VALUES (gen_random_uuid(), :c, :a, 'own', 'p', now(), '{}')",
            c=collection_id, a=users["editor"],
        )
    r = preview(client, token_for(link_id))
    assert r.status_code == 200, r.text
    body = r.json()
    expires_at = run_sql("SELECT expires_at FROM shared_links WHERE id = :l", l=link_id)[0][0]
    assert body == {
        "collection": {
            "title": "Lisbon, May",
            "owner_name": "Owner",
            "member_count": 4,  # owner, editor, viewer, target; not the removed one
            "page_count": 2,
            "cover_url": None,  # until api #175 brings R2
        },
        "role": "editor",
        "expires_at": expires_at.isoformat(),
        "member": False,
    }


def test_the_preview_shows_no_owner_name_when_the_owner_has_none(client):
    owner = new_user()
    collection_id = create(client, owner)
    link_id = add_link_row(collection_id, "viewer")
    body = preview(client, token_for(link_id)).json()
    assert body["collection"]["owner_name"] is None and body["role"] == "viewer"


def test_an_invalid_access_token_on_the_preview_is_treated_as_anonymous(client):
    collection_id, _, link_id = party(client)
    r = client.get("/shared/links/" + token_for(link_id), headers={"Authorization": "Bearer garbage"})
    assert r.status_code == 200 and r.json()["member"] is False


def flip(token, index):
    raw = bytearray(base64.urlsafe_b64decode(token + "="))
    raw[index] ^= 0x01
    return b64url(bytes(raw))


def tampered(link_id):
    good = token_for(link_id)
    return {
        "flipped link id byte": flip(good, 3),
        "flipped mac byte": flip(good, 20),
        "wrong key": token_for(link_id, key="another-share-link-key-0123456789abcdef"),
        "truncated by one": good[:-1],
        "truncated to the id": good[:22],
        "one character more": good + "A",
        "with padding": good + "=",
        "not base64url": good[:-1] + "!",
        "newline": good + "%0A",
        "the link id alone": str(link_id),
        "empty mac": b64url(uuid.UUID(str(link_id)).bytes + bytes(16)),
    }


def test_a_tampered_token_is_a_generic_404_on_the_preview_and_on_join(client):
    collection_id, users, link_id = party(client)
    assert preview(client, token_for(link_id)).status_code == 200
    for name, token in tampered(link_id).items():
        r = preview(client, token)
        assert (r.status_code, r.json()) == (404, NOT_FOUND), name
        assert "Lisbon" not in r.text and "Owner" not in r.text
        r = join(client, users["stranger"], token)
        assert (r.status_code, r.json()) == (404, NOT_FOUND), name
    assert users["stranger"] not in roles(collection_id)


def test_a_non_canonical_spelling_of_a_valid_token_is_refused(client):
    collection_id, _, link_id = party(client)
    good = token_for(link_id)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    # The last of 43 characters carries 4 data bits and 2 spare ones.
    index = alphabet.index(good[-1])
    variants = [good[:-1] + alphabet[(index & ~0b11) | spare] for spare in range(4)]
    variants.remove(good)
    for variant in variants:
        assert base64.urlsafe_b64decode(variant + "=") == base64.urlsafe_b64decode(good + "=")
        assert preview(client, variant).json() == NOT_FOUND


@pytest.mark.parametrize("make_stale", ["expire", "revoke", "delete"])
def test_a_link_that_no_longer_works_is_a_generic_410(client, make_stale):
    collection_id, users, link_id = party(client)
    token = token_for(link_id)
    if make_stale == "expire":
        run_sql("UPDATE shared_links SET expires_at = now() - interval '1 second' WHERE id = :l", l=link_id)
        expected = gone("link_expired")
    elif make_stale == "revoke":
        assert client.delete(path(collection_id, "links", link_id), headers=auth(users["owner"])).status_code == 204
        expected = gone("link_revoked")
    else:
        assert client.delete(path(collection_id), headers=auth(users["owner"])).status_code == 204
        expected = gone("collection_deleted")
    for r in (preview(client, token), preview(client, token, users["editor"]), join(client, users["stranger"], token)):
        assert (r.status_code, r.json()) == (410, expected)
        assert "Lisbon" not in r.text and "Owner" not in r.text
    assert users["stranger"] not in roles(collection_id)


def test_a_member_joining_through_a_link_that_no_longer_works_still_gets_their_role(client):
    collection_id, users, link_id = party(client)
    run_sql("UPDATE shared_links SET revoked_at = now() WHERE id = :l", l=link_id)
    r = join(client, users["viewer"], token_for(link_id))
    assert r.status_code == 200 and r.json()["role"] == "viewer"


def test_rotating_the_key_kills_every_link(clean_db, monkeypatch):
    with TestClient(main.app) as c:
        owner = add_named_user(c)
        collection_id = create(c, owner)
        link = get_link(c, owner, collection_id).json()
    monkeypatch.setenv("SHARE_LINK_KEY", "a-new-share-link-key-after-rotation-0123")
    with TestClient(main.app) as c:
        token = link["url"][len(URL_PREFIX):]
        assert preview(c, token).json() == NOT_FOUND
        # The same link id, rebuilt with the new key, is a new URL.
        again = get_link(c, owner, collection_id).json()
        assert again["link_id"] == link["link_id"] and again["url"] != link["url"]
        assert preview(c, token_for(link["link_id"], "a-new-share-link-key-after-rotation-0123")).status_code == 200


def test_the_link_key_is_required(monkeypatch):
    monkeypatch.delenv("SHARE_LINK_KEY")
    with pytest.raises(RuntimeError, match="SHARE_LINK_KEY is not set"):
        with TestClient(main.app):
            pass


def test_a_short_link_key_is_refused_without_quoting_it(monkeypatch):
    monkeypatch.setenv("SHARE_LINK_KEY", "short-key-xyzzy")
    with pytest.raises(RuntimeError, match="SHARE_LINK_KEY is shorter than 32") as err:
        with TestClient(main.app):
            pass
    assert "xyzzy" not in str(err.value)


def test_tokens_never_reach_the_log(client):
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(main.JsonFormatter())
    logging.getLogger("accounts").addHandler(handler)
    try:
        collection_id, users, _ = party(client)
        link = get_link(client, users["owner"], collection_id, reset=True).json()
        token = token_for(link["link_id"])
        preview(client, token)
        join(client, users["stranger"], token)
        preview(client, flip(token, 20))
    finally:
        logging.getLogger("accounts").removeHandler(handler)
    out = buf.getvalue()
    assert token not in out and token[22:] not in out
    paths = [json.loads(line).get("path") for line in out.splitlines()]
    assert "/shared/links/{token}" in paths and "/shared/links/{token}/join" in paths


# --- 12: join -----------------------------------------------------------------------------


def test_join_adds_the_member_with_the_links_role(client):
    collection_id, users, link_id = party(client)
    stranger = users["stranger"]
    r = join(client, stranger, token_for(link_id))
    assert r.status_code == 200 and r.json() == {"collection_id": str(collection_id), "role": "editor"}
    row = run_sql(
        "SELECT role, via_link_id FROM shared_members WHERE collection_id = :c AND user_id = :u",
        c=collection_id, u=stranger,
    )
    assert row == [("editor", link_id)]
    assert run_sql("SELECT join_count FROM shared_links WHERE id = :l", l=link_id) == [(1,)]
    assert preview(client, token_for(link_id), stranger).json()["member"] is True


def test_join_is_idempotent_for_a_member(client):
    collection_id, users, link_id = party(client)
    stranger = users["stranger"]
    viewer_link = add_link_row(collection_id, "viewer")
    join(client, stranger, token_for(link_id))
    before = state(collection_id)
    for token in (token_for(link_id), token_for(viewer_link)):
        r = join(client, stranger, token)
        assert r.status_code == 200 and r.json() == {"collection_id": str(collection_id), "role": "editor"}
    assert state(collection_id) == before
    assert run_sql("SELECT join_count FROM shared_links WHERE id = :l", l=link_id) == [(1,)]


def test_join_without_a_display_name_is_409_profile_required(client):
    collection_id, _, link_id = party(client)
    nameless = new_user()
    before = state(collection_id)
    for body in (None, {}, {"display_name": None}):
        r = join(client, nameless, token_for(link_id), body)
        assert r.status_code == 409 and reason(r) == "profile_required"
    assert state(collection_id) == before
    r = join(client, nameless, token_for(link_id), {"display_name": " x" * 30})
    assert r.status_code == 422 and reason(r) == "invalid_name"
    r = join(client, nameless, token_for(link_id), {"display_name": "  Sam "})
    assert r.status_code == 200 and r.json()["role"] == "editor"
    assert client.get("/shared/profile", headers=auth(nameless)).json() == {"display_name": "Sam"}


def test_join_keeps_an_existing_display_name(client):
    collection_id, users, link_id = party(client)
    r = join(client, users["stranger"], token_for(link_id), {"display_name": "Someone else"})
    assert r.status_code == 200
    assert client.get("/shared/profile", headers=auth(users["stranger"])).json() == {"display_name": "Stranger"}


def test_the_tenth_member_joins_and_the_eleventh_is_409_collection_full(client):
    collection_id, users, link_id = party(client)  # 4 members and one removed
    for _ in range(5):
        add_row(collection_id, new_user(), "viewer")
    assert join(client, users["stranger"], token_for(link_id)).status_code == 200  # the 10th
    late = add_named_user(client, "Late")
    r = join(client, late, token_for(link_id))
    assert r.status_code == 409 and reason(r) == "collection_full"
    assert sum(role != "removed" for role in roles(collection_id).values()) == 10
    # A member who leaves makes room.
    client.delete(path(collection_id, "members", users["viewer"]), headers=auth(users["viewer"]))
    assert join(client, late, token_for(link_id)).status_code == 200


def test_join_is_403_cannot_join_when_the_owner_blocked_the_caller(client):
    collection_id, users, link_id = party(client)
    stranger = users["stranger"]
    run_sql("INSERT INTO shared_blocks (blocker_id, blocked_id) VALUES (:a, :b)", a=users["editor"], b=stranger)
    # A block by another member does not keep them out...
    assert join(client, stranger, token_for(link_id)).status_code == 200
    client.delete(path(collection_id, "members", stranger), headers=auth(stranger))
    # ...the owner's does.
    run_sql("INSERT INTO shared_blocks (blocker_id, blocked_id) VALUES (:a, :b)", a=users["owner"], b=stranger)
    r = join(client, stranger, token_for(link_id))
    assert r.status_code == 403 and r.json() == {"reason": "cannot_join", "detail": "You can't join this collection."}
    assert stranger not in roles(collection_id)


def test_100_joined_collections_is_the_limit(client):
    collection_id, users, link_id = party(client)
    stranger = users["stranger"]
    someone = new_user()
    run_sql(
        "WITH c AS (INSERT INTO shared_collections (id, owner_id, title) "
        "SELECT gen_random_uuid(), CAST(:o AS uuid), 'c' || g FROM generate_series(1, 100) g RETURNING id) "
        "INSERT INTO shared_members (collection_id, user_id, role) SELECT id, CAST(:u AS uuid), 'viewer' FROM c",
        o=someone, u=stranger,
    )
    r = join(client, stranger, token_for(link_id))
    assert r.status_code == 409 and reason(r) == "collection_limit"
    # Collections they own do not count: one fewer joined lets them in.
    run_sql(
        "DELETE FROM shared_members WHERE user_id = :u AND collection_id = "
        "(SELECT collection_id FROM shared_members WHERE user_id = :u LIMIT 1)", u=stranger,
    )
    create(client, stranger)
    assert join(client, stranger, token_for(link_id)).status_code == 200


# --- limits (design 6.5) -----------------------------------------------------------------


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_30_joins_an_hour_then_429_with_retry_after(client):
    clock = Clock()
    main.app.state.share_limits.joins.clock = clock
    collection_id, users, link_id = party(client)
    stranger = users["stranger"]
    bad = flip(token_for(link_id), 20)
    for _ in range(29):
        assert join(client, stranger, bad).status_code == 404
    assert join(client, stranger, token_for(link_id)).status_code == 200  # the 30th counts, too
    r = join(client, stranger, token_for(link_id))
    assert r.status_code == 429 and reason(r) == "rate_limited"
    assert r.headers["Retry-After"] == "3600"
    clock.now += 1800
    assert join(client, stranger, bad).headers["Retry-After"] == "1800"
    # Per user.
    assert join(client, users["editor"], token_for(link_id)).status_code == 200
    clock.now += 1800
    assert join(client, stranger, token_for(link_id)).status_code == 200


def test_20_link_resets_a_day_then_429_with_retry_after(client):
    clock = Clock()
    main.app.state.share_limits.resets.clock = clock
    collection_id, users, _ = party(client)
    owner = users["owner"]
    for _ in range(20):
        assert get_link(client, owner, collection_id, reset=True).status_code == 200
    r = get_link(client, owner, collection_id, reset=True)
    assert r.status_code == 429 and reason(r) == "rate_limited" and r.headers["Retry-After"] == "86400"
    assert len(live_links(collection_id)) == 1
    # Fetching the live link is not a reset.
    assert get_link(client, owner, collection_id).status_code == 200
    assert get_link(client, owner, collection_id, "viewer").status_code == 200
    clock.now += 86400
    assert get_link(client, owner, collection_id, reset=True).status_code == 200


def test_refused_resets_do_not_count(client):
    collection_id, users, _ = party(client)
    for _ in range(25):
        assert get_link(client, users["editor"], collection_id, reset=True).status_code == 403
    assert get_link(client, users["editor"], collection_id).status_code == 200


def test_60_public_lookups_a_minute_per_ip_then_429_with_retry_after(client):
    clock = Clock()
    main.app.state.share_limits.lookups.clock = clock
    _, _, link_id = party(client)
    token = token_for(link_id)
    for i in range(60):
        token_or_bad = token if i % 2 else "x"
        assert preview(client, token_or_bad).status_code in (200, 404)
    r = preview(client, token)
    assert r.status_code == 429 and reason(r) == "rate_limited" and r.headers["Retry-After"] == "60"
    # The key is the peer (TestClient's is "testclient", not loopback);
    # another address has its own minute.
    limiter = main.app.state.share_limits.lookups
    assert set(limiter._hits) == {"testclient"}
    assert limiter.hit("203.0.113.7") is None
    clock.now += 60
    assert preview(client, token).status_code == 200


def previews_from(peer, token, *headers):
    """One preview per headers dict, through the app, from a connection
    whose peer is `peer` (the ASGI client address, which uvicorn sets).
    Returns the status codes and the lookup limiter's count per key."""

    async def run():
        async with main.app.router.lifespan_context(main.app):
            limiter = main.app.state.share_limits.lookups
            limiter.clock = Clock()
            transport = httpx.ASGITransport(app=main.app, client=(peer, 50123))
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                codes = [(await c.get("/shared/links/" + token, headers=h)).status_code for h in headers]
            return codes, {key: len(hits) for key, hits in limiter._hits.items()}

    return asyncio.run(run())


def cf(address):
    return {"CF-Connecting-IP": address}


@pytest.fixture
def live_token(clean_db):
    with TestClient(main.app) as client:
        _, _, link_id = party(client)
    return token_for(link_id)


@pytest.mark.parametrize("peer", ["127.0.0.1", "::1"])
def test_from_a_loopback_peer_the_preview_limit_counts_cf_connecting_ip(live_token, peer):
    codes, counts = previews_from(peer, live_token, cf("198.51.100.7"), cf("198.51.100.7"))
    assert codes == [200, 200]
    assert counts == {"198.51.100.7": 2}


def test_from_any_other_peer_cf_connecting_ip_is_ignored(live_token):
    codes, counts = previews_from("203.0.113.5", live_token, cf("198.51.100.7"), cf("198.51.100.8"))
    assert codes == [200, 200]
    assert counts == {"203.0.113.5": 2}


@pytest.mark.parametrize("peer", ["127.0.0.1", "::1", "203.0.113.5"])
def test_without_the_header_the_peer_counts(live_token, peer):
    assert previews_from(peer, live_token, {}) == ([200], {peer: 1})


def test_two_header_addresses_have_a_minute_each(live_token):
    a, b = cf("198.51.100.7"), cf("198.51.100.8")
    codes, counts = previews_from("127.0.0.1", live_token, *([a] * 60 + [a, b, {}, a]))
    assert codes == [200] * 60 + [429, 200, 200, 429]
    assert counts == {"198.51.100.7": 60, "198.51.100.8": 1, "127.0.0.1": 1}


def test_a_header_that_is_not_one_address_counts_as_the_peer(live_token):
    headers = [cf(""), cf("unknown"), cf("198.51.100.7, 198.51.100.8")]
    assert previews_from("127.0.0.1", live_token, *headers) == ([200] * 3, {"127.0.0.1": 3})


def test_the_header_address_counts_in_one_spelling(live_token):
    headers = [cf("2001:DB8::0001"), cf("2001:db8::1")]
    assert previews_from("::1", live_token, *headers) == ([200, 200], {"2001:db8::1": 2})


def test_the_rate_limiter_drops_idle_keys():
    import sharing

    clock = Clock()
    limiter = sharing.RateLimiter(2, 10, clock)
    limiter.SWEEP_AT = 3
    for key in ("a", "b", "c"):
        assert limiter.hit(key) is None
    clock.now += 11
    assert limiter.hit("d") is None  # four keys: a, b and c had no hit in the window
    assert set(limiter._hits) == {"d"}
    assert limiter.hit("e") is None
    assert set(limiter._hits) == {"d", "e"}


# --- the change feed (design 4.1) -------------------------------------------------------------


def test_every_membership_and_collection_change_is_in_the_feed_in_order(client):
    owner, editor, viewer = add_named_user(client, "Ann"), add_named_user(client, "Ed"), add_named_user(client, "Vi")
    collection_id = create(client, owner)
    c = collection_id
    h = auth(owner)
    expected = [(1, "collection", c), (2, "member", owner)]
    assert feed(c) == expected

    client.put(path(c), headers=h, json={"title": "Porto"})
    client.put(path(c), headers=h, json={"title": "Porto"})  # unchanged: nothing
    expected.append((3, "collection", c))
    editor_link = get_link(client, owner, c).json()
    viewer_link = get_link(client, owner, c, "viewer", reset=True).json()  # links are not in the feed
    join(client, editor, token_for(editor_link["link_id"]))
    join(client, editor, token_for(editor_link["link_id"]))  # already a member: nothing
    join(client, viewer, token_for(viewer_link["link_id"]))
    expected += [(4, "member", editor), (5, "member", viewer)]
    client.patch(path(c, "members", viewer), headers=h, json={"role": "editor"})
    client.patch(path(c, "members", viewer), headers=h, json={"role": "editor"})  # unchanged: nothing
    client.delete(path(c, "members", viewer), headers=h)  # removed
    client.delete(path(c, "members", viewer), headers=h)  # the removed row deleted
    expected += [(6, "member", viewer), (7, "member", viewer), (8, "member", viewer)]
    client.post(path(c, "owner"), headers=h, json={"user_id": str(editor)})
    expected += [(9, "collection", c), (10, "member", owner), (11, "member", editor)]
    client.delete(path(c, "members", owner), headers=h)  # the old owner leaves
    expected.append((12, "member", owner))
    client.delete(path(c, "links", editor_link["link_id"]), headers=auth(editor))  # not in the feed
    # Refused requests write nothing.
    client.put(path(c), headers=auth(viewer), json={"title": "No"})
    client.delete(path(c, "members", editor), headers=auth(editor))

    assert feed(c) == expected
    assert seq_of(c) == 12
    times = [row[0] for row in run_sql("SELECT at FROM shared_changes WHERE collection_id = :c ORDER BY seq", c=c)]
    assert times == sorted(times)


def test_change_numbers_are_per_collection(client):
    owner = add_named_user(client)
    a, b = create(client, owner), create(client, owner)
    client.put(path(a), headers=auth(owner), json={"title": "A"})
    assert [row[0] for row in feed(a)] == [1, 2, 3]
    assert [row[0] for row in feed(b)] == [1, 2]


# --- concurrency -----------------------------------------------------------------------------


async def _wait_for_lock_waiters(engine, n, timeout=10.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        async with engine.connect() as conn:
            waiting = (
                await conn.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity "
                        "WHERE datname = current_database() AND wait_event_type = 'Lock'"
                    )
                )
            ).scalar_one()
        if waiting >= n:
            return
        if loop.time() > deadline:
            raise AssertionError("expected {} requests waiting for the collection lock, saw {}".format(n, waiting))
        await asyncio.sleep(0.02)


def race(collection_id, *requests):
    """Holds the collection's row lock while the requests start, one after
    another, until each one waits for it; then lets go. Without the lock in
    the routes they would all have read the same state before writing.
    Each request is (method, path, user, body); returns the answers."""

    async def run():
        async with main.app.router.lifespan_context(main.app):
            engine = db.create_engine(TEST_URL, poolclass=NullPool)
            transport = httpx.ASGITransport(app=main.app, raise_app_exceptions=False)
            try:
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                    async with engine.connect() as holder:
                        tx = await holder.begin()
                        await holder.execute(
                            text("SELECT 1 FROM shared_collections WHERE id = :c FOR UPDATE"), {"c": collection_id}
                        )
                        tasks = []
                        for n, (method, url, user, body) in enumerate(requests, start=1):
                            tasks.append(asyncio.ensure_future(c.request(method, url, headers=auth(user), json=body)))
                            await _wait_for_lock_waiters(engine, n)
                        await tx.rollback()
                    return await asyncio.gather(*tasks)
            finally:
                await engine.dispose()

    return asyncio.run(run())


def test_two_joins_at_9_members_add_exactly_one(clean_db):
    with TestClient(main.app) as client:
        collection_id, users, link_id = party(client)  # 4 members
        for _ in range(5):
            add_row(collection_id, new_user(), "viewer")  # 9
        a, b = add_named_user(client, "A"), add_named_user(client, "B")
        url = "/shared/links/{}/join".format(token_for(link_id))
    answers = race(collection_id, ("POST", url, a, None), ("POST", url, b, None))
    assert [r.status_code for r in answers] == [200, 409], [r.text for r in answers]
    assert answers[1].json()["reason"] == "collection_full"
    assert sum(role != "removed" for role in roles(collection_id).values()) == 10
    assert run_sql("SELECT join_count FROM shared_links WHERE id = :l", l=link_id) == [(1,)]


def test_a_join_waiting_behind_a_reset_sees_the_link_revoked(clean_db):
    with TestClient(main.app) as client:
        collection_id, users, link_id = party(client)
    answers = race(
        collection_id,
        ("POST", path(collection_id, "links"), users["owner"], {"role": "editor", "reset": True}),
        ("POST", "/shared/links/{}/join".format(token_for(link_id)), users["stranger"], None),
    )
    assert answers[0].status_code == 200
    assert (answers[1].status_code, answers[1].json()) == (410, gone("link_revoked"))
    assert users["stranger"] not in roles(collection_id)
    assert live_links(collection_id) == [uuid.UUID(answers[0].json()["link_id"])]


def test_a_reset_waiting_behind_a_join_revokes_the_link_after_it(clean_db):
    with TestClient(main.app) as client:
        collection_id, users, link_id = party(client)
    answers = race(
        collection_id,
        ("POST", "/shared/links/{}/join".format(token_for(link_id)), users["stranger"], None),
        ("POST", path(collection_id, "links"), users["owner"], {"role": "editor", "reset": True}),
    )
    assert [r.status_code for r in answers] == [200, 200]
    assert roles(collection_id)[users["stranger"]] == "editor"
    assert live_links(collection_id) == [uuid.UUID(answers[1].json()["link_id"])]


def test_two_link_fetches_at_once_make_one_link(clean_db):
    with TestClient(main.app) as client:
        owner, editor = add_named_user(client), add_named_user(client, "Ed")
        collection_id = create(client, owner)
        add_row(collection_id, editor, "editor")
        request = {"role": "viewer"}
    answers = race(
        collection_id,
        ("POST", path(collection_id, "links"), owner, request),
        ("POST", path(collection_id, "links"), editor, request),
    )
    assert [r.status_code for r in answers] == [200, 200]
    assert answers[0].json() == answers[1].json()
    assert len(link_rows(collection_id)) == 1


def test_two_resets_at_once_leave_one_live_link(clean_db):
    with TestClient(main.app) as client:
        collection_id, users, link_id = party(client)
        body = {"role": "editor", "reset": True}
    answers = race(
        collection_id,
        ("POST", path(collection_id, "links"), users["owner"], body),
        ("POST", path(collection_id, "links"), users["owner"], body),
    )
    assert [r.status_code for r in answers] == [200, 200]
    assert live_links(collection_id) == [uuid.UUID(answers[1].json()["link_id"])]
    assert len(link_rows(collection_id)) == 3


def test_two_transfers_at_once_leave_one_owner(clean_db):
    with TestClient(main.app) as client:
        collection_id, users, _ = party(client)
        owner = users["owner"]
    answers = race(
        collection_id,
        ("POST", path(collection_id, "owner"), owner, {"user_id": str(users["editor"])}),
        ("POST", path(collection_id, "owner"), owner, {"user_id": str(users["target"])}),
    )
    assert [r.status_code for r in answers] == [200, 403], [r.text for r in answers]
    assert answers[1].json()["reason"] == "forbidden_role"  # no longer the owner
    now = roles(collection_id)
    assert [u for u, role in now.items() if role == "owner"] == [users["editor"]]
    assert run_sql("SELECT owner_id FROM shared_collections WHERE id = :c", c=collection_id) == [(users["editor"],)]


def test_a_removal_and_a_role_change_at_once_end_in_order(clean_db):
    with TestClient(main.app) as client:
        collection_id, users, _ = party(client)
        owner, target = users["owner"], users["target"]
    answers = race(
        collection_id,
        ("DELETE", path(collection_id, "members", target), owner, None),
        ("PATCH", path(collection_id, "members", target), owner, {"role": "viewer"}),
    )
    # The PATCH runs second and so brings the removed member back in.
    assert [r.status_code for r in answers] == [204, 200]
    assert roles(collection_id)[target] == "viewer"
    assert [row[1:] for row in feed(collection_id)[-2:]] == [("member", target), ("member", target)]
