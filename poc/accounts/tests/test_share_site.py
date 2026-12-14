"""The share link's web page, robots.txt and the universal-link file
(collaboration v0, api #179, WEB-1; design 8, Q6, Q8), against a real
Postgres, with R2 faked (tests/fake_r2.py): nothing leaves the process.

Every request names its Host, as a browser does. share_site is imported
only inside the tests that need it, so on a branch without it each test
fails on its own."""

from __future__ import annotations

import asyncio
import base64
import datetime as dt
import hashlib
import io
import json
import logging
import re
import uuid
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient

import main
from tests import fake_r2
from tests.conftest import run_sql
from tests.fake_r2 import check_signature
from tests.test_sharing import (  # noqa: F401 -- client is a fixture
    Clock,
    add_link_row,
    add_row,
    auth,
    client,
    create,
    flip,
    get_link,
    path,
    preview,
    set_name,
    token_for,
)
from tests.test_sharing_pages import add_asset, item, make_doc, r2  # noqa: F401 -- r2 is a fixture
from tests.test_usage import new_user

SHARE_HOST = "share.miranote.app"
AASA = "/.well-known/apple-app-site-association"
R2_ORIGIN = fake_r2.ENDPOINT
NOT_FOUND_ROUTE = {"detail": "Not Found"}  # FastAPI's answer for a route that does not exist
CJK = re.compile("[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")


def page(client, token, lang=None, host=SHARE_HOST, **kwargs):
    headers = {"Host": host} if host else {}
    if lang:
        headers["Accept-Language"] = lang
    return client.get("/s/" + token, headers=headers, follow_redirects=False, **kwargs)


# --- reading the HTML ------------------------------------------------------------------------


class Node:
    def __init__(self, tag: str, attrs: Dict[str, Optional[str]], parent: Optional["Node"]):
        self.tag, self.attrs, self.parent = tag, attrs, parent
        self.children: List[Any] = []  # Node or str

    @property
    def classes(self) -> List[str]:
        return (self.attrs.get("class") or "").split()

    def text(self) -> str:
        return " ".join("".join(c if isinstance(c, str) else c.text() for c in self.children).split())

    def all(self, tag: Optional[str] = None, cls: Optional[str] = None) -> List["Node"]:
        found = []
        for child in self.children:
            if isinstance(child, Node):
                if (tag is None or child.tag == tag) and (cls is None or cls in child.classes):
                    found.append(child)
                found.extend(child.all(tag, cls))
        return found

    def one(self, tag: Optional[str] = None, cls: Optional[str] = None) -> "Node":
        found = self.all(tag, cls)
        assert len(found) == 1, (tag, cls, len(found))
        return found[0]


VOID = {"meta", "link", "img", "br", "input", "path"}


class _Parser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = self.node = Node("#root", {}, None)
        self.style = None

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs), self.node)
        self.node.children.append(node)
        if tag not in VOID:
            self.node = node

    def handle_startendtag(self, tag, attrs):
        self.node.children.append(Node(tag, dict(attrs), self.node))

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        assert self.node.tag == tag, (self.node.tag, tag)
        self.node = self.node.parent

    def handle_data(self, data):
        self.node.children.append(data)


def parse(html: str) -> Node:
    parser = _Parser()
    parser.feed(html)
    parser.close()
    assert parser.node is parser.root  # every element closed
    return parser.root


def meta(doc: Node, key: str, value: str) -> Optional[str]:
    found = [m.attrs.get("content") for m in doc.all("meta") if m.attrs.get(key) == value]
    assert len(found) <= 1
    return found[0] if found else None


def cards(doc: Node) -> List[Dict[str, Any]]:
    out = []
    for li in doc.all("li", "card"):
        img = [n for n in li.all("img") if "snapshot" in n.classes]
        voice = li.all("p", "voice")
        out.append({
            "title": li.one("h2").text(),
            "meta": li.one("p", "meta").text(),
            "image": img[0].attrs["src"] if img else None,
            "placeholder": li.one("div", "placeholder").text() if li.all("div", "placeholder") else None,
            "voice": voice[0].text() if voice else None,
        })
    return out


def links(doc: Node) -> Dict[str, str]:
    """Link text -> href."""
    return {a.text(): a.attrs.get("href") for a in doc.all("a")}


# --- set-up ------------------------------------------------------------------------------------


def add_page(collection_id, author, title="Tram 28", age_days=0.0, snapshot=None, voice=0, mode="own",
             date=dt.datetime(2026, 12, 8, 9, 0, tzinfo=dt.timezone.utc), items=None):
    """A saved page, written straight to the table: `snapshot` "ready" or
    "pending" gives it a snapshot file in that state; `voice` clips are
    sound items naming audio files. Returns (page id, snapshot id)."""
    page_id = uuid.uuid4()
    snapshot_id = add_asset(collection_id, author, 1000, state=snapshot, page_id=page_id, kind="snapshot") \
        if snapshot else None
    items = list(items or [])
    for _ in range(voice):
        items.append(item("sound", add_asset(collection_id, author, 1000, page_id=page_id, kind="audio")))
    doc = make_doc(author, items, title=title)
    run_sql(
        "INSERT INTO shared_pages (id, collection_id, author_id, mode, title, memory_date, doc, snapshot_asset_id, "
        "created_at) VALUES (:p, :c, :a, :m, :t, :d, CAST(:doc AS jsonb), :s, now() - CAST(:age AS interval))",
        p=page_id, c=collection_id, a=author, m=mode, t=title, d=date, doc=json.dumps(doc), s=snapshot_id,
        age=dt.timedelta(days=age_days),
    )
    return page_id, snapshot_id


def r2_key_of(url: str) -> str:
    return unquote(urlsplit(url).path).split("/", 2)[2]  # /<bucket>/<key>


def lisbon(client, owner_name="Annika", role="editor"):
    """A collection owned by Annika (or a nameless owner), with an editor
    and a viewer who have names, a removed member, and a link of `role`."""
    users = {name: new_user() for name in ("owner", "editor", "viewer", "removed")}
    if owner_name:
        set_name(client, users["owner"], owner_name)
    set_name(client, users["editor"], "Zebulon")
    set_name(client, users["viewer"], "Quintessa")
    set_name(client, users["removed"], "Rumpelina")
    collection_id = create(client, users["owner"])
    add_row(collection_id, users["editor"], "editor")
    add_row(collection_id, users["viewer"], "viewer")
    add_row(collection_id, users["removed"], "removed")
    return collection_id, users, add_link_row(collection_id, role)


# --- the page: what it shows (design 8.1, Q6) -------------------------------------------------


def test_an_editor_link_shows_the_collection_for_someone_without_the_app(client, r2):
    collection_id, users, link_id = lisbon(client)
    _, older_snap = add_page(collection_id, users["owner"], "Tram 28", age_days=2, snapshot="ready")
    _, newer_snap = add_page(collection_id, users["editor"], "Belem at dusk", age_days=1, snapshot="ready",
                             date=dt.datetime(2026, 12, 9, 23, 30, tzinfo=dt.timezone.utc))
    token = token_for(link_id)
    r = page(client, token)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "text/html; charset=utf-8"
    doc = parse(r.text)
    assert doc.one("html").attrs["lang"] == "en"
    assert doc.one("title").text() == "Lisbon, May \u00b7 MiraNote"
    assert doc.one("h1").text() == "Lisbon, May"
    assert doc.one("p", "invite").text() == "Annika invited you to add pages"
    assert doc.one("p", "counts").text() == "2 pages \u00b7 3 members"  # owner, editor, viewer; not the removed one
    hrefs = links(doc)
    assert hrefs["Get MiraNote"] == "https://miranote.app/"  # SHARE_INSTALL_URL's default
    assert hrefs["Open in MiraNote"] == "miranote://s/" + token
    assert hrefs["See all 2 pages in MiraNote"] == "https://miranote.app/"
    assert hrefs["Privacy"] == "https://miranote.app/privacy/"
    # Newest first, each with its title, date and who added it.
    found = cards(doc)
    assert [(c["title"], c["meta"], c["voice"], c["placeholder"]) for c in found] == [
        ("Belem at dusk", "Dec 9, 2026 \u00b7 Added by a member", None, None),
        ("Tram 28", "Dec 8, 2026 \u00b7 Added by Annika", None, None),
    ]
    # Snapshots and the cover (the newest page's, no cover set) are 1 h GET
    # URLs of the bucket, signed here: no call to R2.
    assert [r2_key_of(c["image"]) for c in found] == [fake_r2.key(collection_id, s) for s in (newer_snap, older_snap)]
    cover = doc.one("img", "cover").attrs["src"]
    assert r2_key_of(cover) == fake_r2.key(collection_id, newer_snap)
    for url in [cover] + [c["image"] for c in found]:
        assert url.startswith(R2_ORIGIN + "/")
        assert parse_qs(urlsplit(url).query)["X-Amz-Expires"] == ["3600"] and check_signature(url, "GET", {})
    assert r2.requests == []
    # Rich previews in Messages: the title and the cover.
    assert meta(doc, "property", "og:title") == "Lisbon, May"
    assert meta(doc, "property", "og:image") == cover


def test_the_report_link_writes_to_the_safety_address_with_the_link_id(client):
    collection_id, _, link_id = lisbon(client)
    r = page(client, token_for(link_id))
    href = links(parse(r.text))["Report this page"]
    to, _, query = href.partition("?")
    assert to == "mailto:safety@miranote.app"
    fields = parse_qs(query)
    assert fields["subject"] == ["Report a shared collection"]
    assert fields["body"] == ["Link id: {}\n\nWhat is wrong:\n".format(link_id)]
    # Cloudflare's email obfuscation would rewrite a proxied mailto link
    # (miranote-web 6cba9b7): it is marked off.
    assert re.search(r"<!--email_off--><a href=\"mailto:[^\"]+\">Report this page</a><!--/email_off-->", r.text)


def test_a_viewer_link_invites_to_view(client):
    _, _, link_id = lisbon(client, role="viewer")
    doc = parse(page(client, token_for(link_id)).text)
    assert doc.one("p", "invite").text() == "Annika invited you to view"


def test_without_an_owner_name_the_page_names_no_one(client):
    collection_id, users, link_id = lisbon(client, owner_name=None)
    add_page(collection_id, users["owner"], "Tram 28")
    doc = parse(page(client, token_for(link_id)).text)
    assert doc.one("p", "invite").text() == "You're invited to add pages"
    assert cards(doc)[0]["meta"] == "Dec 8, 2026 \u00b7 Added by a member"
    viewer_link = add_link_row(collection_id, "viewer")
    doc = parse(page(client, token_for(viewer_link)).text)
    assert doc.one("p", "invite").text() == "You're invited to view"


def test_a_page_without_a_ready_snapshot_is_a_placeholder_card(client, r2):
    collection_id, users, link_id = lisbon(client)
    add_page(collection_id, users["editor"], "No snapshot", age_days=2)
    add_page(collection_id, users["editor"], "Snapshot still uploading", age_days=1, snapshot="pending")
    r = page(client, token_for(link_id))
    doc = parse(r.text)
    assert [(c["title"], c["image"], c["placeholder"]) for c in cards(doc)] == [
        ("Snapshot still uploading", None, "No preview yet"),
        ("No snapshot", None, "No preview yet"),
    ]
    assert not doc.all("img") and meta(doc, "property", "og:image") is None
    assert "img-src " + R2_ORIGIN + ";" in r.headers["content-security-policy"]


def test_without_storage_every_card_is_a_placeholder_and_no_image_is_allowed(client):
    assert main.app.state.storage is None  # the tests' environment has no R2_* setting
    collection_id, users, link_id = lisbon(client)
    add_page(collection_id, users["editor"], "Tram 28", snapshot="ready")
    r = page(client, token_for(link_id))
    doc = parse(r.text)
    assert r.status_code == 200 and [c["placeholder"] for c in cards(doc)] == ["No preview yet"]
    assert not doc.all("img")
    assert "img-src 'none';" in r.headers["content-security-policy"]


def test_a_voice_clip_is_an_icon_and_a_count_never_the_audio(client, r2):
    collection_id, users, link_id = lisbon(client)
    one, _ = add_page(collection_id, users["editor"], "One clip", age_days=2, voice=1, snapshot="ready")
    two, _ = add_page(collection_id, users["owner"], "Two clips", age_days=1, voice=2,
                      items=[item("text"), item("image")])
    r = page(client, token_for(link_id))
    found = cards(parse(r.text))
    assert [(c["title"], c["voice"]) for c in found] == [
        ("Two clips", "2 voice clips \u00b7 listen in MiraNote"),
        ("One clip", "1 voice clip \u00b7 listen in MiraNote"),
    ]
    assert "<svg" in r.text and "<audio" not in r.text and ".m4a" not in r.text.lower()
    audio = run_sql("SELECT id FROM shared_assets WHERE kind = 'audio'")
    assert len(audio) == 3
    for (asset_id,) in audio:
        assert str(asset_id) not in r.text.lower()


def test_more_than_six_pages_show_the_six_newest_and_see_all(client, r2):
    collection_id, users, link_id = lisbon(client)
    for n in range(8):
        add_page(collection_id, users["editor"], "Page {}".format(n), age_days=8 - n, snapshot="ready")
    doc = parse(page(client, token_for(link_id)).text)
    assert [c["title"] for c in cards(doc)] == ["Page 7", "Page 6", "Page 5", "Page 4", "Page 3", "Page 2"]
    assert doc.one("p", "counts").text() == "8 pages \u00b7 3 members"
    assert doc.one("p", "more").text() == "See all 8 pages in MiraNote"
    assert "Page 1" not in doc.text() and "Page 0" not in doc.text()


def test_one_page_and_no_pages(client):
    collection_id, users, link_id = lisbon(client)
    token = token_for(link_id)
    doc = parse(page(client, token).text)
    assert doc.one("p", "empty").text() == "No pages here yet."
    assert doc.one("p", "counts").text() == "0 pages \u00b7 3 members"
    assert not doc.all("ul", "pages") and not doc.all("p", "more")
    add_page(collection_id, users["editor"], "  ")  # a blank title
    doc = parse(page(client, token).text)
    assert doc.one("p", "counts").text() == "1 page \u00b7 3 members"
    assert [c["title"] for c in cards(doc)] == ["Untitled"]
    assert doc.one("p", "more").text() == "See this page in MiraNote"


def test_a_page_made_together_names_no_one(client):
    collection_id, users, link_id = lisbon(client)
    add_page(collection_id, users["owner"], "Picnic", mode="together")
    assert cards(parse(page(client, token_for(link_id)).text))[0]["meta"] == "Dec 8, 2026 \u00b7 Made together"


# The Chinese the page must show, escaped to keep this file ASCII
# (static/share/copy.html has the words as written), with what each says.
ZH = {
    "invited_add": "Annika\u9080\u8bf7\u4f60\u4e00\u8d77\u6dfb\u52a0\u9875\u9762",  # Annika invited you to add pages (together)
    "invited_view": "Annika\u9080\u8bf7\u4f60\u67e5\u770b\u8fd9\u4e2a\u5408\u96c6",  # Annika invited you to view this collection
    "invited_add_anonymous": "\u6709\u4eba\u9080\u8bf7\u4f60\u4e00\u8d77\u6dfb\u52a0\u9875\u9762",  # someone invited you to add pages
    "invited_view_anonymous": "\u6709\u4eba\u9080\u8bf7\u4f60\u67e5\u770b\u8fd9\u4e2a\u5408\u96c6",  # someone invited you to view this collection
    "counts": "1 \u9875 \u00b7 3 \u4f4d\u6210\u5458",  # 1 page, 3 members
    "meta_owner": "2026\u5e7412\u67088\u65e5 \u00b7 \u7531Annika\u6dfb\u52a0",  # Dec 8, 2026, added by Annika
    "meta_member": "2026\u5e7412\u67088\u65e5 \u00b7 \u7531\u4e00\u4f4d\u6210\u5458\u6dfb\u52a0",  # ..., added by a member
    "meta_together": "2026\u5e7412\u67088\u65e5 \u00b7 \u591a\u4eba\u4e00\u8d77\u5236\u4f5c",  # ..., made by several people together
    "voice": "1 \u6bb5\u8bed\u97f3 \u00b7 \u5728 MiraNote \u4e2d\u6536\u542c",  # 1 voice clip, listen in MiraNote
    "no_preview": "\u6682\u65e0\u9884\u89c8",  # no preview yet
    "get_app": "\u83b7\u53d6 MiraNote",  # Get MiraNote (the App Store's word)
    "open": "\u5728 MiraNote \u4e2d\u6253\u5f00",  # open in MiraNote
    "see_one": "\u5728 MiraNote \u4e2d\u67e5\u770b\u8fd9\u4e00\u9875",  # see this page in MiraNote
    "see_all": "\u5728 MiraNote \u4e2d\u67e5\u770b\u5168\u90e8 7 \u9875",  # see all 7 pages in MiraNote
    "report": "\u4e3e\u62a5\u6b64\u9875\u9762",  # report this page
    "privacy": "\u9690\u79c1",  # privacy
    "no_pages": "\u8fd9\u91cc\u8fd8\u6ca1\u6709\u9875\u9762\u3002",  # no pages here yet (the app's words)
    "gone_title": "\u6b64\u94fe\u63a5\u5df2\u5931\u6548",  # this link no longer works
    "gone_body": "\u8bf7\u8ba9\u5206\u4eab\u8005\u7ed9\u4f60\u53d1\u4e00\u4e2a\u65b0\u94fe\u63a5\u3002",  # ask the person who shared it for a new link
}


def test_chinese_for_an_accept_language_that_ranks_zh_first(client, r2):
    collection_id, users, link_id = lisbon(client)
    add_page(collection_id, users["owner"], "Tram 28", voice=1)
    token = token_for(link_id)
    r = page(client, token, lang="zh-CN,zh;q=0.9,en;q=0.8")
    assert r.status_code == 200 and r.headers["content-language"] == "zh-Hans"
    doc = parse(r.text)
    assert doc.one("html").attrs["lang"] == "zh-Hans"
    assert doc.one("p", "invite").text() == ZH["invited_add"]
    assert doc.one("p", "counts").text() == ZH["counts"]
    assert [(c["meta"], c["voice"], c["placeholder"]) for c in cards(doc)] == [
        (ZH["meta_owner"], ZH["voice"], ZH["no_preview"]),
    ]
    hrefs = links(doc)
    assert hrefs[ZH["get_app"]] == "https://miranote.app/"
    assert hrefs[ZH["open"]] == "miranote://s/" + token
    assert hrefs[ZH["see_one"]] == "https://miranote.app/"
    assert hrefs[ZH["report"]].startswith("mailto:safety@miranote.app?")
    assert hrefs[ZH["privacy"]] == "https://miranote.app/privacy/"
    # The other states.
    for n in range(6):
        add_page(collection_id, users["editor"], "Page {}".format(n), age_days=1)
    doc = parse(page(client, token, lang="zh").text)
    assert doc.one("p", "more").text() == ZH["see_all"]
    assert cards(doc)[1]["meta"] == ZH["meta_member"]
    viewer = token_for(add_link_row(collection_id, "viewer"))
    assert parse(page(client, viewer, lang="zh").text).one("p", "invite").text() == ZH["invited_view"]
    nameless, nameless_users, nameless_link = lisbon(client, owner_name=None)
    add_page(nameless, nameless_users["owner"], "Picnic", mode="together")
    doc = parse(page(client, token_for(nameless_link), lang="zh").text)
    assert doc.one("p", "invite").text() == ZH["invited_add_anonymous"]
    assert cards(doc)[0]["meta"] == ZH["meta_together"]
    empty = token_for(add_link_row(create(client, new_user(), "Empty"), "viewer"))
    doc = parse(page(client, empty, lang="zh").text)
    assert doc.one("p", "invite").text() == ZH["invited_view_anonymous"]
    assert doc.one("p", "empty").text() == ZH["no_pages"]
    # English pages hold no Chinese.
    assert not CJK.search(page(client, token).text)


@pytest.mark.parametrize("header, lang", [
    (None, "en"),
    ("zh", "zh"),
    ("zh-TW", "zh"),
    ("ZH-hans-CN", "zh"),
    ("en-US,en;q=0.9,zh-CN;q=0.8", "en"),
    ("zh-CN,zh;q=0.9,en;q=0.8", "zh"),
    ("fr-FR, zh;q=0.5", "zh"),  # other languages do not count
    ("fr", "en"),
    ("*", "en"),
    ("en;q=0.5, zh;q=0.6", "zh"),
    ("zh;q=0, en;q=0.1", "en"),  # q=0: not Chinese
    ("zh;q=nan, en;q=0.1", "en"),
    ("zh;q=2, en;q=0.1", "en"),
    ("en, zh", "en"),  # equal weight: the first
    ("zh, en", "zh"),
])
def test_the_language_follows_accept_language(client, header, lang):
    _, _, link_id = lisbon(client)
    r = page(client, token_for(link_id), lang=header)
    assert r.status_code == 200
    assert parse(r.text).one("html").attrs["lang"] == {"en": "en", "zh": "zh-Hans"}[lang]


def test_no_member_name_but_the_owners_and_no_page_text_but_titles(client, r2):
    collection_id, users, link_id = lisbon(client)
    text = item("text")
    text["content"]["text"]["text"] = "SECRET words on the page"
    photo = item("image", add_asset(collection_id, users["editor"], 1000))
    photo["content"]["image"].update(displayName="SECRET photo name", summary="SECRET photo summary")
    sticker = item("sticker", add_asset(collection_id, users["editor"], 1000, kind="sticker"))
    sticker["content"]["sticker"]["prompt"] = "SECRET sticker prompt"
    page_ids = [
        add_page(collection_id, users["editor"], "By the editor", age_days=3, snapshot="ready",
                 items=[text, photo, sticker], voice=1)[0],
        add_page(collection_id, users["owner"], "By the owner", age_days=2, snapshot="ready")[0],
        add_page(collection_id, users["editor"], "Made together", age_days=1, mode="together")[0],
    ]
    run_sql("UPDATE shared_pages SET doc = jsonb_set(doc, '{memory,body}', '\"SECRET body\"')")
    bodies = [page(client, token_for(link_id), lang=lang).text for lang in ("en", "zh")]
    bodies.append(page(client, token_for(add_link_row(collection_id, "viewer"))).text)
    for body in bodies:
        assert "Annika" in body
        for name in ("Zebulon", "Quintessa", "Rumpelina"):
            assert name not in body
        assert "SECRET" not in body
        for some_id in list(users.values()) + page_ids:
            assert str(some_id) not in body.lower()


# --- one generic page for a link that does not work (design 8.2) ------------------------------


def test_unknown_expired_revoked_and_deleted_links_get_one_page_404_or_410(client):
    collection_id, users, link_id = lisbon(client)
    token = token_for(link_id)
    expired = token_for(add_link_row(collection_id, "viewer", expires=dt.timedelta(seconds=-1)))
    revoked_id = add_link_row(create(client, users["owner"], "Porto"))
    run_sql("UPDATE shared_links SET revoked_at = now() WHERE id = :l", l=revoked_id)
    doomed = create(client, users["owner"], "Faro")
    deleted = token_for(add_link_row(doomed))
    assert client.delete(path(doomed), headers=auth(users["owner"])).status_code == 204
    cases = [
        (token_for(uuid.uuid4(), key="another-share-link-key-0123456789"), 404),  # not made with our key
        (flip(token, 20), 404),
        ("x", 404),
        (token + "A", 404),
        (expired, 410),
        (token_for(revoked_id), 410),
        (deleted, 410),
        (token_for(uuid.uuid4()), 410),  # our MAC, no link row: only a collection delete removes one
    ]
    for lang, title, body in (
        ("en", "This link no longer works", "Ask the person who shared it for a new link."),
        ("zh", ZH["gone_title"], ZH["gone_body"]),
    ):
        answers = [page(client, t, lang=lang) for t, _ in cases]
        assert [r.status_code for r in answers] == [code for _, code in cases]
        assert len({r.text for r in answers}) == 1  # the same words, whatever the link
        doc = parse(answers[0].text)
        assert doc.one("h1").text() == title and doc.one("main").all("p")[0].text() == body
        for word in ("Lisbon", "Porto", "Faro", "Annika", "mailto:", "miranote://"):
            assert word not in answers[0].text


def test_a_reset_link_is_gone_on_the_next_request(client):
    collection_id, users, _ = lisbon(client)
    old = get_link(client, users["owner"], collection_id).json()
    assert page(client, token_for(old["link_id"])).status_code == 200
    new = get_link(client, users["owner"], collection_id, reset=True).json()
    r = page(client, token_for(old["link_id"]))
    assert r.status_code == 410 and parse(r.text).one("h1").text() == "This link no longer works"
    assert page(client, token_for(new["link_id"])).status_code == 200


# --- headers (design 8.2) ---------------------------------------------------------------------


def style_hash(html: str) -> str:
    style = re.search(r"<style>(.*?)</style>", html, re.S).group(1)
    return "'sha256-{}'".format(base64.b64encode(hashlib.sha256(style.encode("utf-8")).digest()).decode())


def check_html_headers(r, img_src):
    h = r.headers
    assert h["content-type"] == "text/html; charset=utf-8"
    assert h["x-robots-tag"] == "noindex, nofollow, noarchive"
    assert h["cache-control"] == "no-store"
    assert h["referrer-policy"] == "no-referrer"
    assert h["strict-transport-security"] == "max-age=31536000"
    assert h["content-security-policy"] == (
        "default-src 'none'; img-src {}; style-src {}; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'".format(img_src, style_hash(r.text))
    )
    assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY"
    assert h["vary"] == "Accept-Language"
    doc = parse(r.text)
    assert meta(doc, "name", "robots") == "noindex, nofollow, noarchive"
    assert meta(doc, "name", "referrer") == "no-referrer"
    # Nothing to run and nothing to load but the bucket's images.
    assert not doc.all("script") and not doc.all("link") and "style=" not in r.text
    assert all(img.attrs["src"].startswith(R2_ORIGIN + "/") for img in doc.all("img"))


def test_every_html_answer_has_the_headers(client, r2):
    clock = Clock()
    main.app.state.share_limits.lookups.clock = clock
    collection_id, users, link_id = lisbon(client)
    add_page(collection_id, users["editor"], "Tram 28", snapshot="ready")
    expired = token_for(add_link_row(collection_id, "viewer", expires=dt.timedelta(seconds=-1)))
    answers = {
        200: page(client, token_for(link_id)),
        404: page(client, flip(token_for(link_id), 20), lang="zh"),
        410: page(client, expired),
    }
    for _ in range(57):
        page(client, "x")
    answers[429] = page(client, token_for(link_id))
    for status, r in answers.items():
        assert r.status_code == status
        check_html_headers(r, R2_ORIGIN)
    assert answers[429].headers["retry-after"] == "60"
    assert parse(answers[429].text).one("h1").text() == "Too many tries"
    main.app.state.storage = None
    clock.now += 60
    check_html_headers(page(client, token_for(link_id)), "'none'")


# --- robots.txt and the universal-link file ---------------------------------------------------


def test_robots_txt_disallows_everything(client):
    r = client.get("/robots.txt", headers={"Host": SHARE_HOST})
    assert r.status_code == 200
    assert r.text == "User-agent: *\nDisallow: /\n"
    assert r.headers["content-type"] == "text/plain; charset=utf-8"


DESIGN_8_5 = {"applinks": {"details": [{"appIDs": ["W7U365VR4U.ai.miranote.app"],
                                        "components": [{"/": "/s/*", "comment": "share links"}]}]}}


def test_the_universal_link_file_is_design_8_5_as_json_with_no_redirect(client):
    r = client.get(AASA, headers={"Host": SHARE_HOST}, follow_redirects=False)
    assert r.status_code == 200 and "location" not in r.headers
    assert r.headers["content-type"] == "application/json"
    assert r.json() == DESIGN_8_5


def test_the_universal_link_file_takes_the_app_ids_from_the_settings(clean_db, monkeypatch):
    import config

    monkeypatch.setattr(config, "APPLE_TEAM_ID", "ABCDE12345")
    with TestClient(main.app) as c:
        ids = c.get(AASA, headers={"Host": SHARE_HOST}).json()["applinks"]["details"][0]["appIDs"]
    assert ids == ["ABCDE12345.ai.miranote.app"]
    # Both teams while the app moves (design 8.5).
    monkeypatch.setenv("SHARE_APP_IDS", "W7U365VR4U.ai.miranote.app, ABCDE12345.ai.miranote.app")
    with TestClient(main.app) as c:
        ids = c.get(AASA, headers={"Host": SHARE_HOST}).json()["applinks"]["details"][0]["appIDs"]
    assert ids == ["W7U365VR4U.ai.miranote.app", "ABCDE12345.ai.miranote.app"]


# --- host routing --------------------------------------------------------------------------------


def test_the_share_routes_answer_only_on_the_share_host(client):
    collection_id, users, link_id = lisbon(client)
    token = token_for(link_id)
    for host in (None, "api.miranote.app", "beta-accounts.miranote.app", "miranote.app", "localhost",
                 "127.0.0.1:8007", "share.miranote.app.example.com", "xshare.miranote.app", "[::1]:8007"):
        headers = {"Host": host} if host else {}
        for route in ("/s/" + token, "/robots.txt", AASA):
            r = client.get(route, headers=headers, follow_redirects=False)
            assert (r.status_code, r.json()) == (404, NOT_FOUND_ROUTE), (host, route)
        assert client.get("/no/such/route", headers=headers).json() == NOT_FOUND_ROUTE
        # The API routes are unaffected.
        assert client.get("/health", headers=headers).status_code == 200
        assert client.get("/shared/links/" + token, headers=headers).json()["collection"]["title"] == "Lisbon, May"
    # Lookups from another host do not count against the share page's limit.
    assert set(main.app.state.share_limits.lookups._hits) == {"testclient"}
    assert len(main.app.state.share_limits.lookups._hits["testclient"]) == 9  # the JSON previews
    for host in ("share.miranote.app", "SHARE.MiraNote.app", "share.miranote.app:443", "share.miranote.app."):
        assert page(client, token, host=host).status_code == 200, host
        assert client.get("/robots.txt", headers={"Host": host}).status_code == 200
    assert client.get("/health", headers={"Host": SHARE_HOST}).status_code == 200


def test_the_share_host_is_a_setting(clean_db, monkeypatch):
    monkeypatch.setenv("SHARE_HOST", "localhost")
    with TestClient(main.app) as c:
        _, _, link_id = lisbon(c)
        assert page(c, token_for(link_id), host="localhost:8007").status_code == 200
        assert page(c, token_for(link_id), host=SHARE_HOST).status_code == 404


@pytest.mark.parametrize("name, value", [
    ("SHARE_HOST", "https://share.miranote.app"),
    ("SHARE_HOST", "share.miranote.app:443"),
    ("SHARE_INSTALL_URL", "http://testflight.apple.com/join/abc"),
    ("SHARE_INSTALL_URL", "javascript:alert(1)"),
    ("SHARE_SAFETY_EMAIL", "safety"),
    ("SHARE_SAFETY_EMAIL", "a@b.app, c@d.app"),
    ("SHARE_APP_IDS", "ai.miranote.app"),
])
def test_a_setting_that_cannot_be_right_stops_the_start(clean_db, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=name) as raised:
        with TestClient(main.app):
            pass
    assert value not in str(raised.value)


def test_get_miranote_and_report_follow_the_settings(clean_db, monkeypatch):
    monkeypatch.setenv("SHARE_INSTALL_URL", "https://testflight.apple.com/join/AbCdEf12")
    monkeypatch.setenv("SHARE_SAFETY_EMAIL", "reports@example.org")
    with TestClient(main.app) as c:
        _, _, link_id = lisbon(c)
        hrefs = links(parse(page(c, token_for(link_id)).text))
    assert hrefs["Get MiraNote"] == "https://testflight.apple.com/join/AbCdEf12"
    assert hrefs["Report this page"].startswith("mailto:reports@example.org?")


def test_titles_and_names_are_escaped(client):
    owner = new_user()
    set_name(client, owner, '<i>Ann</i> "A"')
    collection_id = create(client, owner, '<b>Lisbon</b> & "Porto"')
    add_page(collection_id, owner, "<script>x</script>")
    r = page(client, token_for(add_link_row(collection_id)))
    assert "<b>" not in r.text and "<i>" not in r.text and "<script>" not in r.text
    assert "&lt;b&gt;Lisbon&lt;/b&gt; &amp; &#34;Porto&#34;" in r.text
    doc = parse(r.text)
    assert doc.one("h1").text() == '<b>Lisbon</b> & "Porto"'
    assert meta(doc, "property", "og:title") == '<b>Lisbon</b> & "Porto"'
    assert doc.one("p", "invite").text() == '<i>Ann</i> "A" invited you to add pages'
    assert cards(doc)[0]["title"] == "<script>x</script>"


# --- the per-IP limit and the log --------------------------------------------------------------


def test_60_lookups_a_minute_per_ip_across_the_page_and_the_json_preview(client):
    clock = Clock()
    main.app.state.share_limits.lookups.clock = clock
    _, _, link_id = lisbon(client)
    token = token_for(link_id)
    for n in range(30):
        assert page(client, token if n % 2 else "x").status_code in (200, 404)
        assert preview(client, token).status_code == 200
    r = page(client, token)
    assert r.status_code == 429 and r.headers["retry-after"] == "60"
    assert preview(client, token).status_code == 429
    # robots.txt and the universal-link file are not lookups.
    assert client.get("/robots.txt", headers={"Host": SHARE_HOST}).status_code == 200
    assert client.get(AASA, headers={"Host": SHARE_HOST}).status_code == 200
    clock.now += 60
    assert page(client, token).status_code == 200


def test_from_the_tunnel_the_page_counts_the_visitors_address(clean_db):
    with TestClient(main.app) as c:
        _, _, link_id = lisbon(c)
    token = token_for(link_id)

    async def run():
        async with main.app.router.lifespan_context(main.app):
            limiter = main.app.state.share_limits.lookups
            limiter.clock = Clock()
            transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 50123))
            async with httpx.AsyncClient(transport=transport, base_url="http://" + SHARE_HOST) as c:
                visitor = {"CF-Connecting-IP": "198.51.100.7"}
                codes = [(await c.get("/s/" + token, headers=visitor)).status_code for _ in range(61)]
                codes.append((await c.get("/s/" + token, headers={"CF-Connecting-IP": "198.51.100.8"})).status_code)
            return codes, {key: len(hits) for key, hits in limiter._hits.items()}

    codes, counts = asyncio.run(run())
    assert codes == [200] * 60 + [429, 200]
    assert counts == {"198.51.100.7": 60, "198.51.100.8": 1}


def test_tokens_never_reach_the_log(client):
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(main.JsonFormatter())
    logging.getLogger("accounts").addHandler(handler)
    try:
        _, _, link_id = lisbon(client)
        token = token_for(link_id)
        assert page(client, token).status_code == 200
        assert page(client, flip(token, 20)).status_code == 404
        assert client.get("/s/{}/more".format(token), headers={"Host": SHARE_HOST}).status_code == 404
        assert page(client, token, host="api.miranote.app").status_code == 404
    finally:
        logging.getLogger("accounts").removeHandler(handler)
    out = buf.getvalue()
    assert token not in out and token[22:] not in out and token[:21] not in out
    paths = [json.loads(line).get("path") for line in out.splitlines()]
    assert paths.count("/s/{token}") == 3 and "/s/{token}/more" in paths
