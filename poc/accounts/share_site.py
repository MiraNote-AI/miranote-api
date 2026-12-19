"""The share link's web page, the universal-link file and robots.txt
(collaboration v0, api #179, WEB-1; design 8, Q6 and Q8).

    GET /s/{token}                               -> HTML: what was shared, read-only
    GET /robots.txt                              -> Disallow: /
    GET /.well-known/apple-app-site-association  -> applinks for /s/* (design 8.5)

These answer only on the share host (SHARE_HOST, share.miranote.app; the
Host header's name, any port). On any other host they answer 404 as an
unknown route does; the API routes answer on every host as before.

The page is for someone without the app (design 8.4): iOS opens the app
itself when it is installed. It shows the collection's title, the owner's
display name, the page and member counts, the cover and the 6 newest pages
as their snapshots, each with its title, date and who added it, and Get
MiraNote, Open in MiraNote (miranote://s/<token>) and Report. It shows no
other member's name, no page text but titles, and no audio: a page's
voice clips are an icon and a count (design 8.1-8.2, Q6). Images are 1 h
presigned GET URLs, signed here with no call to R2 (storage.py).

It reads the link and the collection on every request, with the token
check, generic answers and per-IP limit of the JSON preview (route 11,
sharing.py): an unknown token is 404 and a link that no longer works 410,
on one page with the same words (design 8.2), and every lookup counts
against the same 60 a minute per IP as route 11's. The request log writes
the path as /s/{token} (main.py).

English, or Simplified Chinese when Accept-Language ranks zh first (design
8 names no language). The templates and their words are in
static/share/: the org's no-CJK check (MiraNote-AI/.github,
checks/no_cjk_or_emoji.py) allows localized text in UI files under a
static/ directory, and keeps it out of Python sources. Nothing there is
served as a file; the stylesheet goes inline, allowed by its hash in the
Content-Security-Policy.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import uuid
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urlsplit

import jinja2
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from markupsafe import Markup  # jinja2's own dependency
from sqlalchemy import and_, func, literal_column, select

import config
import sharing
import storage

router = APIRouter()

TEMPLATES = config.HERE / "static" / "share"
NEWEST_PAGES = 6  # Q6
OPEN_URL = "miranote://s/"  # the app's scheme (design 8.4)

_env = jinja2.Environment(
    loader=jinja2.FileSystemLoader(str(TEMPLATES)),
    autoescape=True,
    undefined=jinja2.StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)
# The words of the page, per language (static/share/copy.html).
STRINGS: Dict[str, Dict[str, Any]] = _env.get_template("copy.html").module.strings  # type: ignore[attr-defined]
LANGUAGES = ("en", "zh")
HTML_LANG = {"en": "en", "zh": "zh-Hans"}
CSS = (TEMPLATES / "share.css").read_text(encoding="utf-8")
CSS_HASH = "'sha256-{}'".format(base64.b64encode(hashlib.sha256(CSS.encode("utf-8")).digest()).decode())

ROBOTS = "User-agent: *\nDisallow: /\n"


class Site:
    """The settings of the share host (config.share_site_settings)."""

    def __init__(self, host: str, install_url: str, safety_email: str, app_ids: List[str]):
        self.host = host
        self.install_url = install_url
        self.safety_email = safety_email
        self.app_ids = app_ids


def from_config() -> Site:
    return Site(**config.share_site_settings())


def _site(request: Request) -> Site:
    """The share host's settings, or a 404 like an unknown route's for any
    other host."""
    site: Site = request.app.state.share_site
    try:
        host = (request.url.hostname or "").rstrip(".")
    except ValueError:  # a Host header that does not parse
        host = ""
    if host != site.host:
        raise HTTPException(status_code=404)
    return site


# --- Language ----------------------------------------------------------------------


def language(accept_language: Optional[str]) -> str:
    """The page's language: "zh" when Accept-Language ranks a zh tag (zh,
    zh-CN, zh-TW, zh-Hans, ...) above every en tag, else "en". Other
    languages do not count, so "fr, zh;q=0.8" is Chinese; at equal weight
    the first one wins."""
    best, best_q = "en", 0.0
    for part in (accept_language or "").split(","):
        tag, _, params = part.partition(";")
        primary = tag.strip().lower().split("-")[0]
        if primary not in LANGUAGES:
            continue
        q = 1.0
        for param in params.split(";"):
            name, _, value = param.partition("=")
            if name.strip().lower() == "q":
                try:
                    q = float(value.strip())
                except ValueError:
                    q = 0.0
        if not 0 < q <= 1:  # q=0 means "not this one"; NaN and out of range are ignored
            continue
        if q > best_q:
            best, best_q = primary, q
    return best


# --- Answers ------------------------------------------------------------------------


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return "{}://{}".format(parts.scheme.lower(), parts.netloc.lower())


def _csp(request: Request) -> str:
    """Images only from the bucket's endpoint (the presigned URLs' origin),
    or none without storage; the inline stylesheet by its hash; nothing
    else (design 8.2)."""
    store = request.app.state.storage
    images = _origin(store.client.meta.endpoint_url) if store is not None else "'none'"
    return "; ".join((
        "default-src 'none'",
        "img-src " + images,
        "style-src " + CSS_HASH,
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    ))


def html_headers(request: Request, lang: str) -> Dict[str, str]:
    """Every HTML answer's headers (design 8.2, issue #179), with the rest
    of the website's set (miranote-web site/_headers)."""
    return {
        "X-Robots-Tag": "noindex, nofollow, noarchive",
        "Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
        "Strict-Transport-Security": "max-age=31536000",
        "Content-Security-Policy": _csp(request),
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Content-Language": HTML_LANG[lang],
        "Vary": "Accept-Language",
    }


def _render(request: Request, lang: str, status: int, template: str, extra_headers: Optional[Dict[str, str]] = None,
            **context: Any) -> HTMLResponse:
    body = _env.get_template(template).render(
        s=STRINGS[lang],
        html_lang=HTML_LANG[lang],
        css=Markup(CSS),  # the stylesheet as written; its hash is in the CSP
        privacy_url="https://miranote.app/privacy/",
        **context,
    )
    headers = html_headers(request, lang)
    headers.update(extra_headers or {})
    return HTMLResponse(body, status_code=status, headers=headers)


def _message(request: Request, lang: str, status: int, kind: str, headers: Optional[Dict[str, str]] = None):
    """The generic page: "gone" for a 404 and every 410 (the same words,
    so a guess learns nothing; design 8.2), "busy" for a 429."""
    return _render(request, lang, status, "message.html", headers, kind=kind)


def _report_href(request: Request, link_id: uuid.UUID) -> str:
    """mailto: the safety address (design 8.1). The link id goes in the
    body so a report can be traced to its collection: it is not a working
    link (a token also needs the MAC), and it names no person."""
    site: Site = request.app.state.share_site
    subject = "Report a shared collection"
    body = "Link id: {}\n\nWhat is wrong:\n".format(link_id)
    return "mailto:{}?subject={}&body={}".format(site.safety_email, quote(subject), quote(body))


# --- GET /s/{token} -------------------------------------------------------------------

# The voice clips of a page: its items of kind "sound" (sharing_pages.check_doc).
_VOICE_CLIPS = func.jsonb_array_length(
    func.jsonb_path_query_array(
        sharing.pages.c.doc, literal_column("""'$.memory.items[*] ? (@.content.kind == "sound")'::jsonpath""")
    )
)


async def _newest_pages(request: Request, conn: Any, collection: Any, owner_name: Optional[str]) -> List[Dict[str, Any]]:
    """The 6 newest pages (by when they were added), each with its title,
    date, byline, snapshot URL (None: a placeholder) and number of voice
    clips. The byline names the owner only: anyone else is "a member", and
    a page made together names no one (design 8.2)."""
    pages, assets = sharing.pages, sharing.assets
    rows = (
        await conn.execute(
            select(
                pages.c.title,
                pages.c.memory_date,
                pages.c.mode,
                pages.c.author_id,
                assets.c.id.label("snapshot_id"),
                _VOICE_CLIPS.label("voice_clips"),
            )
            .select_from(
                pages.outerjoin(
                    assets,
                    and_(
                        assets.c.id == pages.c.snapshot_asset_id,
                        assets.c.collection_id == pages.c.collection_id,
                        assets.c.kind == "snapshot",
                        assets.c.state == "ready",
                    ),
                )
            )
            .where(pages.c.collection_id == collection.id)
            .order_by(pages.c.created_at.desc(), pages.c.id)
            .limit(NEWEST_PAGES)
        )
    ).all()
    store = request.app.state.storage
    newest = []
    for row in rows:
        if row.mode == "together":
            byline = ("together", None)
        elif row.author_id == collection.owner_id and owner_name:
            byline = ("owner", owner_name)
        else:
            byline = ("member", None)
        image = None
        if row.snapshot_id is not None and store is not None:
            image = store.presign_get(storage.object_key(collection.id, row.snapshot_id))
        newest.append({
            "title": row.title.strip(),
            "date": row.memory_date.astimezone(dt.timezone.utc).date(),
            "byline": byline,
            "image": image,
            "voice_clips": row.voice_clips or 0,
        })
    return newest


async def _preview(request: Request, link_id: uuid.UUID) -> Dict[str, Any]:
    """What the page shows, read now. ShareError 410 for a link that no
    longer works (sharing._check_link), as route 11."""
    collections, links, profiles, pages = sharing.collections, sharing.links, sharing.profiles, sharing.pages
    async with request.app.state.engine.connect() as conn:
        link = (await conn.execute(select(links).where(links.c.id == link_id))).one_or_none()
        sharing._check_link(link, sharing._now())
        collection = (
            await conn.execute(select(collections).where(collections.c.id == link.collection_id))
        ).one_or_none()
        if collection is None:  # deleted since the link was read
            raise sharing._gone("collection_deleted")
        owner_name = (
            await conn.execute(select(profiles.c.display_name).where(profiles.c.user_id == collection.owner_id))
        ).scalar_one_or_none()
        page_count = (
            await conn.execute(select(func.count()).select_from(pages).where(pages.c.collection_id == collection.id))
        ).scalar_one()
        return {
            "title": collection.title,
            "owner_name": owner_name,
            "role": link.role,
            "member_count": await sharing._member_count(conn, collection.id),
            "page_count": page_count,
            "cover_url": await sharing._cover_url(request, conn, collection),
            "pages": await _newest_pages(request, conn, collection, owner_name),
        }


@router.get("/s/{token}", response_class=HTMLResponse)
async def share_page(token: str, request: Request):
    """The collection behind a share link, read-only, for someone without
    the app (design 8). Public."""
    site = _site(request)
    lang = language(request.headers.get("accept-language"))
    try:
        sharing._limit(request.app.state.share_limits.lookups, sharing.client_ip(request))
    except sharing.ShareError as exc:
        return _message(request, lang, exc.status, "busy", exc.headers)
    link_id = sharing.read_token(request.app.state.share_link_key, token)
    if link_id is None:
        return _message(request, lang, 404, "gone")
    try:
        preview = await _preview(request, link_id)
    except sharing.ShareError as exc:
        return _message(request, lang, exc.status, "gone")
    return _render(
        request, lang, 200, "page.html",
        install_url=site.install_url,
        open_url=OPEN_URL + token,
        report_href=_report_href(request, link_id),
        **preview,
    )


# --- robots.txt and the universal-link file --------------------------------------------------------


@router.get("/robots.txt", response_class=PlainTextResponse)
async def robots(request: Request):
    _site(request)
    return PlainTextResponse(ROBOTS, headers={"Strict-Transport-Security": "max-age=31536000",
                                              "X-Content-Type-Options": "nosniff"})


@router.get("/.well-known/apple-app-site-association")
async def apple_app_site_association(request: Request):
    """The file iOS reads (through Apple's CDN) to open share links in the
    app (design 8.5): application/json, served here with no redirect."""
    site = _site(request)
    body = {"applinks": {"details": [{
        "appIDs": site.app_ids,
        "components": [{"/": "/s/*", "comment": "share links"}],
    }]}}
    return JSONResponse(body, headers={"Strict-Transport-Security": "max-age=31536000",
                                       "X-Content-Type-Options": "nosniff"})
