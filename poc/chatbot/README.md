# Chatbot POC (backend)

A FastAPI demo of multi-turn chat with native OpenAI-style function
calling. The agent answers questions about the documents in `DOCS_ROOT`
using three tools: `list_docs`, `read_doc`, and `search_docs`. For local
dev, `POST /config` switches the docs directory at runtime when the
server runs with `CHATBOT_ALLOW_CONFIG=1`.

`read_doc` is polymorphic by file extension: plain text / markdown, PDF
(.pdf), Word (.docx), and images (OCR via tesseract).

**This POC ships no UI of its own.** The shared web UI lives in
`poc/text-clean-expand/static/index.html` and talks to this server's
`/chat`, `/health`, `/sessions/*`, and `/config` endpoints cross-origin.

Design spec: `docs/specs/2026-05-28-chatbot-with-tools-design.md`.

## Setup

```bash
cd poc/chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env: put your LLM_API_KEY in, pick a provider
```

DeepSeek is the default. Any OpenAI-compatible provider that supports
tool calling works (Gemini's OpenAI shim, OpenAI proper, Moonshot).

### Optional: image OCR

To let `read_doc` extract text from images you also need the tesseract
binary on the system:

```bash
brew install tesseract tesseract-lang   # macOS
```

Without it, `read_doc` on a `.png/.jpg/...` returns a friendly error
pointing back here. All other formats work out of the box.

## Run

Easiest: from the repo root, `./start-all.sh` brings up all four POC
servers (text on 8001, voice on 8005, chat on 8003, retrieval on 8004) at once with
prefixed log streams. Ctrl-C stops them all.

To run just the chatbot backend on its own:

```bash
# from the repo root
PYTHONPATH=. ./poc/chatbot/.venv/bin/python3 -m uvicorn poc.chatbot.main:app \
    --port 8003 --reload
```

The UI lives at <http://localhost:8001/> (served by text-clean-expand) --
click the **Chat** tab. CORS is allow-all so the cross-origin call works.

## Try it (curl)

```bash
# First turn -- server mints a session_id
curl -s -X POST http://localhost:8003/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"what files are available?"}' | python3 -m json.tool

# Follow-up with the returned session_id
curl -s -X POST http://localhost:8003/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"<paste>","message":"summarize the Q3 plans"}' | python3 -m json.tool

# Switch docs root at runtime (local dev: start the server with
# CHATBOT_ALLOW_CONFIG=1, otherwise /config answers 404)
curl -s -X POST http://localhost:8003/config \
  -H 'Content-Type: application/json' \
  -d '{"docs_root":"/some/other/dir"}' | python3 -m json.tool
```

## Demo questions

Try these in the Chat tab of the unified UI against the bundled
`demo_data/docs/` (markdown ADRs + a PDF + a DOCX + a PNG):

1. **English / markdown / `list_docs`:** _"What docs do we have?"_
2. **English / markdown / `read_doc`:** _"What ships in Q3 2026?"_
3. **中文 / markdown / `search_docs`:** _"团队里谁负责 iOS?"_
4. **English / PDF / `read_doc`:** _"What are the four open questions
   in the architecture snapshot PDF?"_
5. **中文 / DOCX / `read_doc`:** _"在 Q2 回顾会上 mengjia 接的 action
   item 有哪些？"_
6. **English / image / `read_doc`:** _"What's still un-checked on the
   whiteboard TODO?"_  (requires tesseract -- see Setup)
7. **Switch docs root:** with the server started with
   `CHATBOT_ALLOW_CONFIG=1`, type a new path into the "Docs root" row at
   the top of the Chat tab and click Apply. The agent cannot switch it.

Tool chips under each assistant reply show which tools were called and
what came back.

## Tests

```bash
# from the repo root
PYTHONPATH=. python3 -m pytest poc/chatbot/tests -v
```

## Tools available to the model

| Name | Purpose | Caps |
|---|---|---|
| `list_docs(subdir)` | List files under a subdir of `DOCS_ROOT`. | 200 files |
| `read_doc(path)` | Read a file. Dispatches on extension: text/markdown, PDF, DOCX, image (OCR). | 32 KB truncated |
| `search_docs(query, max_hits)` | Case-insensitive substring search across **UTF-8 text files only** -- PDFs/DOCX/images are invisible to it; use `read_doc` for those. | 200 files, 160-char snippet |
| `clean_text(text, context?)` | Fix spelling, grammar and punctuation and give messy text structure, adding no content. Delegates to text-clean-expand `/clean`. | -- |
| `expand_text(text, context?)` | Finish the note with one or two closing sentences; the note stays as written. Delegates to `/expand`. | -- |
| `polish_text(text, context?)` | Final editing pass -- word choice + flow. Delegates to `/polish`. | -- |
| `shorten_text(text, target)` | Shorter version. `target` 30%/50%/tweet. Delegates to `/shorten`. | -- |
| `extract_keywords(text, max)` | 5-10 salient keywords with score. Delegates to `/keywords`. | max 20 |
| `generate_caption(text, style)` | 1-2 sentence caption. `style` instagram/diary/tweet. Delegates to `/caption`. | -- |
| `find_quote(text, max, lang)` | Find quotes/poetry that fit a mood. Delegates to retrieval POC `/quotes`. May return 0 matches. Offered only when the retrieval server answered at startup. | -- |

All `read_doc`/`list_docs`/`search_docs` calls resolve paths under
`DOCS_ROOT`; anything escaping is rejected with
`{"error": "...outside DOCS_ROOT"}`.

A request with `notes` runs in journal mode: the docs tools are withheld
and `create_note` (a draft of a new page) joins. A request with `page`
runs in canvas mode: the docs and text tools are withheld, and the page
tools join (`edit_page`, `set_background`, `clear_background`,
`look_at_page`, `restyle_photo`), plus one tool that puts new words on
the page. That is `add_text(text, role?, below?)` when `page.can` lists
`"add_text"` (the app lands it), and otherwise `create_note`, whose body
the app lands on the page being edited. The page tools are handoffs: the
app reads their arguments from `tool_trace`.

## HTTP API

| Method | Path | Body | Notes |
|---|---|---|---|
| POST | `/chat` | `{session_id?, message}` | Main chat endpoint. |
| GET  | `/sessions/{sid}` | -- | Dump full history (debug). |
| DELETE | `/sessions/{sid}` | -- | Clear a session. |
| GET  | `/health` | -- | `{status, model, tools}`. Needs no token. |
| POST | `/config` | `{docs_root}` | Local dev only: 404 unless the server runs with `CHATBOT_ALLOW_CONFIG=1`. Validate + replace `docs_root` at runtime. Returns the resolved absolute path. |

## Configuration

See `.env.example`. The important knobs:

- `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` -- provider switch.
- `DOCS_ROOT` -- initial directory. Can be changed at runtime via
  `POST /config` (UI Docs root row), only when `CHATBOT_ALLOW_CONFIG=1`.
- `CHATBOT_ALLOW_CONFIG` -- local dev only. `1` turns on `POST /config`;
  unset (the default, and the beta) answers 404 there.
- `MAX_TOOL_ITERATIONS` -- safety cap on the tool-call loop.
- `SESSION_TTL_SECONDS` -- idle eviction for in-memory sessions.
- `TEXT_API_URL` -- URL of the text-clean-expand server. Defaults to
  `http://localhost:8001`. The chatbot's `*_text`, `extract_keywords`,
  and `generate_caption` tools HTTP-delegate to this server. If the
  text server is down, the corresponding tools return a friendly error
  message and the agent recovers. Each call carries the `/chat`
  request's own `Authorization` header and a fresh `X-Request-ID`, so
  the text service's gate sees the caller: the beta token as before, or
  a signed-in writer, whose `/expand` and `/polish` calls are metered to
  them as `expand`.
- `IMAGE_API_URL` -- URL of the image-generation server. Defaults to
  `http://localhost:8002`. Canvas mode's `look_at_page` calls its
  `/describe` with the `/chat` request's own `Authorization` header and
  a fresh `X-Request-ID`, as the text tools do. `/describe` is not
  metered; a signed-in writer's look counts toward their rate limit on
  that service.
- `RETRIEVAL_API_URL` -- URL of the retrieval POC server. Defaults to
  `http://localhost:8004`. The chatbot's `find_quote` tool
  HTTP-delegates to this server. At startup the chatbot asks its
  `/health` once (2 s timeout); if it does not answer, no mode offers
  `find_quote` and the log has one warning naming the URL. Start the
  retrieval server first, or restart the chatbot after it. Server down
  later -> tool returns an error and the agent recovers.
