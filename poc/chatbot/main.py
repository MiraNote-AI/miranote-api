"""MiraNote POC -- Chatbot with native function calling.

Backend-only. The shared web UI lives in poc/text-clean-expand/static/
and is served by that POC; it talks to this server cross-origin (CORS
allow-all). See README for run instructions.
"""
from __future__ import annotations

import asyncio
import base64
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

import ai_auth
from openai import OpenAI

from poc.chatbot import canvas, journal, tools
from poc.chatbot.chat_loop import (
    ChatTurnResult, EmptyReply, ToolNotOffered, UnknownSession,
    drop_unrenderable, run_turn,
)
from poc.chatbot.config import ChatbotConfig
from poc.chatbot.image_client import ImageClient
from poc.chatbot.session import SessionStore
from poc.chatbot.retrieval_client import RetrievalClient
from poc.chatbot.text_client import TextClient


load_dotenv(Path(__file__).parent / ".env")

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")

# A relative DOCS_ROOT is anchored to this file's directory, matching how the
# .env next to it is loaded, so startup works regardless of the process CWD.
_docs_root_env = Path(os.getenv("DOCS_ROOT", "./demo_data/docs"))
_initial_docs_root = (
    _docs_root_env if _docs_root_env.is_absolute() else Path(__file__).parent / _docs_root_env
).resolve()

if not LLM_API_KEY:
    raise RuntimeError("LLM_API_KEY is required. Set it in .env")
if not _initial_docs_root.exists() or not _initial_docs_root.is_dir():
    raise RuntimeError(f"DOCS_ROOT does not exist or is not a directory: {_initial_docs_root}")

TEXT_API_URL = os.getenv("TEXT_API_URL", "http://localhost:8001")
RETRIEVAL_API_URL = os.getenv("RETRIEVAL_API_URL", "http://localhost:8004")
IMAGE_API_URL = os.getenv("IMAGE_API_URL", "http://localhost:8002")

config = ChatbotConfig(
    docs_root=_initial_docs_root,
    model=os.getenv("LLM_MODEL", "deepseek-chat"),
    max_tool_iterations=int(os.getenv("MAX_TOOL_ITERATIONS", "6")),
    max_history_messages=int(os.getenv("MAX_HISTORY_MESSAGES", "40")),
    session_ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", "3600")),
    text_client=TextClient(TEXT_API_URL),
    retrieval_client=RetrievalClient(RETRIEVAL_API_URL),
)

client_kwargs: Dict[str, Any] = {"api_key": LLM_API_KEY}
if LLM_BASE_URL:
    client_kwargs["base_url"] = LLM_BASE_URL
client = OpenAI(**client_kwargs)

SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "system.txt").read_text(encoding="utf-8")
JOURNAL_PROMPT = (Path(__file__).parent / "prompts" / "journal.txt").read_text(encoding="utf-8")
# Keyed by whether the app lands add_text (canvas.lands_add_text).
CANVAS_PROMPTS = {add_text: canvas.canvas_prompt(add_text) for add_text in (False, True)}


def _tool_sets(find_quote: bool) -> Dict[str, List[Dict[str, Any]]]:
    """The tools each mode offers the model."""
    base = tools.TOOLS if find_quote else [t for t in tools.TOOLS if t["function"]["name"] != "find_quote"]
    return {
        "plain": base,
        "journal": journal.journal_tools(base),
        "canvas": canvas.canvas_tools(base),
        "canvas_add_text": canvas.canvas_tools(base, add_text=True),
    }


# Every mode offers find_quote until the startup check finds the retrieval
# service unreachable (_check_retrieval). A TestClient that is not entered
# never runs the startup.
TOOL_SETS = _tool_sets(find_quote=True)

image_client = ImageClient(IMAGE_API_URL)

sessions = SessionStore(ttl_seconds=config.session_ttl_seconds)


def _dispatcher_for(authorization: Optional[str]) -> Callable[[str, Dict[str, Any]], Any]:
    """Tool dispatch for one /chat request. The text tools call the text
    service with this request's own Authorization header, since its gate
    answers 401 to a call without one (#136). The /chat gate turns away a
    request without a token before this runs; were one to arrive anyway,
    the text call would go out without a header, the text service would
    answer 401, and the model would get that as the tool's error."""
    text_client = config.text_client.for_caller(authorization) if config.text_client is not None else None

    def dispatch(name: str, args: Dict[str, Any]) -> Any:
        return tools.dispatch(config, name, args, text_client=text_client)

    return dispatch


def _offered_only(
    dispatcher: Callable[[str, Dict[str, Any]], Any],
    turn_tools: List[Dict[str, Any]],
) -> Callable[[str, Dict[str, Any]], Any]:
    """Run only the tools this turn offered the model. Journal and canvas
    mode withhold the docs tools, yet the dispatchers behind them still
    know every name: a read_doc the model invents would read the docs
    corpus into an answer about the user's own notes."""
    offered = frozenset(t["function"]["name"] for t in turn_tools)

    def dispatch(name: str, args: Dict[str, Any]) -> Any:
        if name not in offered:
            raise ToolNotOffered(name)
        return dispatcher(name, args)

    return dispatch


def _check_retrieval() -> None:
    """Once at startup: offer find_quote only if the retrieval service
    answers /health. The beta runs none, so every find_quote there came
    back "unreachable" after a wasted tool round trip. A service that goes
    down later still answers through the dispatcher's "unreachable" error;
    one that comes up later is offered after a restart."""
    global TOOL_SETS
    up = config.retrieval_client.is_up()
    if not up:
        print("[chatbot] WARNING: retrieval service at {} did not answer /health -- "
              "find_quote is not offered".format(RETRIEVAL_API_URL))
    TOOL_SETS = _tool_sets(find_quote=up)


@asynccontextmanager
async def _lifespan(app):
    await asyncio.to_thread(_check_retrieval)
    yield


app = FastAPI(title="MiraNote Chatbot", version="0.2.0", lifespan=_lifespan)

# Reachable from the public internet through the Cloudflare tunnel, so every
# request needs our access token or (while ACCEPT_BETA_TOKENS is on) the beta
# token. Installed before CORSMiddleware on purpose: the most recently added
# middleware is the outermost, and CORS must stay outside the gate to answer a
# browser preflight, which carries no Authorization header.
ai_auth.install(app, metered={"/chat": ai_auth.Metered("chat")})

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class NoteIn(BaseModel):
    title: str = ""
    body: str = ""
    date: str = ""


class ElementIn(BaseModel):
    handle: str
    kind: str
    x: float = 0
    y: float = 0
    w: float = 0
    h: float = 0
    says: str = ""
    point_size: Optional[float] = None
    color: Optional[str] = None
    rotation: Optional[float] = None
    treatment: Optional[str] = None


class PageIn(BaseModel):
    width: float
    height: float
    background: str = ""
    # Text color names the app will accept; stated so the model picks
    # from the palette instead of inventing "warm beige".
    palette: List[str] = []
    elements: List[ElementIn] = []
    omitted: int = 0
    # base64 JPEG of the page as the user sees it. Present on every
    # canvas turn; spent only if the model calls look_at_page.
    image: Optional[str] = None
    # What the app can land beyond the page tools every build has.
    # "add_text": it places add_text's words on the page (miranote-ios#166).
    # Missing, null or unknown names: it cannot.
    can: Optional[List[str]] = None


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str = Field(..., min_length=1, max_length=4000)
    # Present (even empty) = journal mode: ground the reply in the
    # user's own pages and withhold the docs tools.
    notes: Optional[List[NoteIn]] = None
    # Present = canvas mode: the user is editing this page right now.
    # Wins over notes -- the page in front of them is the context.
    page: Optional[PageIn] = None


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    tool_trace: List[Dict[str, Any]]


class ConfigRequest(BaseModel):
    docs_root: str = Field(..., min_length=1)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request):
    canvas_mode = req.page is not None
    journal_mode = req.notes is not None
    message = req.message
    transient_prefix = None
    authorization = request.headers.get("Authorization")
    dispatcher = _dispatcher_for(authorization)
    tool_sets = TOOL_SETS
    turn_tools = tool_sets["plain"]
    prompt = SYSTEM_PROMPT
    action_guard = None

    if canvas_mode:
        page = req.page.model_dump()
        image_b64 = page.pop("image", None)
        # Builds that land add_text get it; every other build writes
        # through create_note, which it lands on this page.
        add_text = canvas.lands_add_text(page.pop("can", None))
        try:
            image_bytes = base64.b64decode(image_b64) if image_b64 else None
        except Exception:  # noqa: BLE001 -- a bad image only costs the look
            image_bytes = None
        # The map rides along on every call but never enters the
        # session: stale coordinates and renumbered handles would have
        # the model confidently edit the wrong element.
        transient_prefix = canvas.render_page(page)
        # look_at_page calls the image service as the caller, like the
        # text tools: its gate answers 401 to a call without a token.
        dispatcher = canvas.build_dispatcher(
            image_bytes, image_client.for_caller(authorization), dispatcher, add_text=add_text,
        )
        turn_tools = tool_sets["canvas_add_text" if add_text else "canvas"]
        prompt = CANVAS_PROMPTS[add_text]
        # A look with no follow-through is how a weak model "tidies" a
        # page into a chat bubble; the guard gives it one corrective
        # turn with the tools still on the table.
        action_guard = canvas.action_guard(add_text)
    elif journal_mode:
        message = journal.compose_user_message(
            req.message, [n.model_dump() for n in req.notes]
        )
        turn_tools = tool_sets["journal"]
        prompt = JOURNAL_PROMPT
    dispatcher = _offered_only(dispatcher, turn_tools)

    try:
        result: ChatTurnResult = await asyncio.to_thread(
            run_turn,
            client=client,
            session_store=sessions,
            session_id=req.session_id,
            user_message=message,
            # journal mode composes notes into the message; language must
            # follow what the USER typed, not the notes block
            language_ref=req.message,
            model=config.model,
            tools=turn_tools,
            tool_dispatcher=dispatcher,
            max_iterations=config.max_tool_iterations,
            max_history=config.max_history_messages,
            system_prompt=prompt,
            transient_prefix=transient_prefix,
            action_guard=action_guard,
        )
    except UnknownSession:
        # Only the session lookup: the app starts a new session on this
        # 404, so any other KeyError in the turn falls through to the 502.
        raise HTTPException(status_code=404, detail="unknown session_id")
    except EmptyReply as e:
        # Never hand the app a blank bubble; let it show its retry card.
        # run_turn stored nothing, so the retry finds the session as it was.
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:  # noqa: BLE001 -- surface LLM/network errors
        raise HTTPException(status_code=502, detail=f"chat failed: {e}")
    # run_turn stored the turn only because it ended in a reply, and from
    # here the answer is always 200.
    return ChatResponse(
        session_id=result.session_id,
        reply=drop_unrenderable(result.reply),
        tool_trace=result.tool_trace,
    )


@app.get("/sessions/{sid}")
async def get_session(sid: str):
    try:
        return {"messages": sessions.get(sid)}
    except KeyError:
        raise HTTPException(status_code=404, detail="unknown session_id")


@app.delete("/sessions/{sid}")
async def delete_session(sid: str):
    sessions.delete(sid)
    return {"status": "deleted"}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": config.model,
        "tools": [t["function"]["name"] for t in TOOL_SETS["plain"]],
    }


def _local_dev_only() -> None:
    """POST /config moves docs_root for every user of the process, and the
    served app's beta token reaches it: it exists only for a server started
    with CHATBOT_ALLOW_CONFIG=1. Otherwise it is a 404 like any unknown
    route, whatever the body."""
    if os.environ.get("CHATBOT_ALLOW_CONFIG") != "1":
        raise HTTPException(status_code=404, detail="Not Found")


@app.post("/config", dependencies=[Depends(_local_dev_only)])
async def update_config(req: ConfigRequest):
    """Mutate runtime config. Currently only docs_root is mutable."""
    try:
        return config.set_docs_root(req.docs_root)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
