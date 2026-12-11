# Voice-to-Text POC

FastAPI service that transcribes audio with [Whisper](https://github.com/openai/whisper)
(local) and optionally post-corrects the output with an LLM (any
OpenAI-compatible provider).

This is a POC. No auth, no upload size limit, no SLAs. Run locally.

> New here? Start with [SETUP.md](SETUP.md) -- a linear first-time
> setup guide. This README is the reference (env vars, response
> schema, provider matrix).

## Quick start

```bash
cd poc/voice-to-text
pip install -r requirements.txt
cp .env.example .env             # edit -- see "LLM configuration" below
uvicorn main:app --host 0.0.0.0 --port 8005
```

First run downloads the Whisper model (~1.5 GB for `medium`).

## Try it without recording anything

`demo_data/` ships three short TTS clips (Chinese, Chinese + English
mixed, English) so you can hit `/transcribe` immediately. See
[`demo_data/README.md`](demo_data/README.md) for what each file
exercises and copy-paste curl commands.

## Web UI

Once the server is running, open <http://localhost:8005/> in a browser.
A single page is served from `static/index.html` with two modes:

- **Upload file** -- pick any audio file from disk and transcribe it.
- **Record (mic)** -- record straight from the browser microphone using
  `MediaRecorder`, then transcribe the resulting clip. Requires
  microphone permission on first click. Works on `localhost` without
  HTTPS; for any other origin the browser will refuse mic access without
  a secure context.

Both modes show `raw_text`, `corrected_text`, the `correction_status`
badge, and the Whisper segments. There's a checkbox to toggle the
`correct` query param per request.

The UI is plain HTML + vanilla JS (no build step, no CDN dependencies)
so it works offline once the page is loaded.

## Transcription engine

`/transcribe` is served by one of three engines (`whisper`, `yanyi`, `funasr`),
chosen at startup with `TRANSCRIBE_ENGINE`; the table compares the first two,
`funasr` is described under "Using the self-hosted STT service":

| | `whisper` (default) | `yanyi` |
|---|---|---|
| Runs on | this host, local model | the hosted YanYi API |
| Latency | 6.6s warm for a 10s clip; up to ~84s with correction | 1.4s measured for a 17.7s clip |
| Startup | loads ~2 GB of weights before serving | loads nothing |
| Size limit | none | 2 MB per request |
| LLM correction | optional, see below | never runs |
| Returns | language, segments, emotion | text and emotion only |

The choice is deliberately per-deployment rather than per-request: the reason
to select one engine is that the other stops costing anything. Switching means
editing `.env` and restarting.

Both engines answer with the same response shape, so no client changes when the
engine does. On the YanYi path `language` is `"unknown"`, `segments` is empty,
and `corrected_text` is `null` with `correction_status` `"skipped"` -- running
a corrector whose worst case is about 60s on top of a 1.4s transcript would
give back the whole reason for the switch. Two fields are additive: `engine`
names the engine that answered, and `truncated` carries YanYi's own report that
it clipped a long recording.

### Using YanYi

```bash
TRANSCRIBE_ENGINE=yanyi
YANYI_API_URL=https://shujv.synology.me/v1/transcribe
YANYI_API_KEY=<partner key>
YANYI_MODE=medium
```

The service refuses to start on an unknown `TRANSCRIBE_ENGINE`, and on
`yanyi` with no key -- a misconfiguration that still answered 200 is what hid
issue #73 for weeks. `GET /health` reports `engine` and `yanyi:
ok|unreachable|unconfigured`, probed once at startup.

Recordings are re-encoded to 16 kHz mono 32 kbps before upload, which is what
YanYi's own recorder produces. This matters because YanYi refuses a body over
2 MB while the iOS recorder writes 44.1 kHz AAC with no length cap; at 32 kbps
that ceiling holds roughly eight minutes of speech. `ffmpeg` must be on PATH
(it already is -- Whisper needs it too); `FFMPEG_BIN` overrides the binary.

The key is a **partner** key: it authorises `/v1/transcribe` and nothing else,
so the `/v1/user/*` quota endpoints answer `token_invalid`. There is no way to
read remaining budget from here; an exhausted account first shows up as a 402
with detail `budget_exhausted`.

### Using the self-hosted STT service (`funasr` engine)

```bash
TRANSCRIBE_ENGINE=funasr
STT_FUNASR_URL=http://127.0.0.1:8790   # default; the service is loopback-only
STT_FUNASR_TOKEN=<token configured for the service>
STT_FUNASR_TIMEOUT=25
```

The engine name is historical: the service now runs Qwen3-ASR-1.7B on this
same Mac, reached over loopback; see `../stt-funasr/`. It decodes once, picks
the request's hotwords that match what it heard, decodes again with those
terms and the page's preceding text as context, and keeps only the context
edits that sound like the audio (see "Per-user context" below). Its `text`
is final and comes back as `raw_text` unchanged: the LLM correction pass is
skipped (`corrected_text` `null`, `correction_status` `"skipped"`, whatever
`correct` says), because the same pass on top of this transcript was measured
worse (`debug/stt-eval/loop3/RESULT.md`: real-voice MER 3.98 -> 6.21, 10
hallucinated terms). Correction still runs on the Whisper fallback. The
service's rule cleanup comes back alongside as `clean_text` (fillers and
stutter repeats removed); it is `null` when Whisper answered.

The service can be stopped, so **any** failure (timeout, refused, bad token,
503 busy, 413 over its duration cap, other 5xx, malformed body) is logged and that request is answered by local Whisper
instead. The user's request never fails because the service is down. Whisper
is therefore preloaded in this mode too, and the response says what happened:
`engine` is `whisper` and `fallback_from` is `"funasr"` on a fallback, while
`fallback_from` is `null` otherwise. `GET /health` reports `funasr:
ok|unreachable|unconfigured`, probed once at startup. The service refuses to
start with `funasr` selected and no URL or token. With `correct` on, a call
reserves a "transcribe" unit as Whisper does (api #153), because a fallback
may run the paid correction pass; when the self-hosted service answered, the
unit is handed back uncharged. With `correct=false` it is unmetered. A
beta-token call reserves only while `METER_BETA_TOKENS` is on.

## Per-user context (`context` field)

The app builds a small personal context **on the device** and sends it with
each request. The server uses it for that request only: it is never stored and
never logged (the log line carries counts, nothing else).

`POST /transcribe` takes an optional multipart text field `context`, a JSON
string:

```json
{
  "hotwords": ["MiraNote", "Trader Joe's", "onboarding"],
  "corrections": [{"from": "TJ", "to": "Trader Joe's"}],
  "history": "text already on the page before this recording"
}
```

- `hotwords`: the user's frequent names, places, brand words, and English words
  that appear inside Chinese text. Up to 500, most important first (the funasr
  engine sends the whole list and its own retrieval step picks the terms
  relevant to this clip, see below).
- `corrections`: pairs the user fixed by hand on earlier transcripts
  (`from` = what the engine heard, `to` = what they meant). Most recent or most
  repeated first.
- `history`: the text on the page just before where this recording goes. Only
  the last 300 characters are kept.

Limits. Anything over is cut **silently**
by order (first items are kept), so send the most important first:

| | limit |
|---|---|
| `hotwords` | 500 items |
| `corrections` | 100 pairs |
| each string | 1-40 characters; empty or longer strings are dropped, not shortened |
| `history` | last 300 characters |
| whole field | 16 KB (UTF-8); if over, items are dropped from the tail of the longer list |

Exact duplicates are removed; case variants are kept. Only a structurally broken field is
an error: invalid JSON, a non-object, `hotwords` not a list, `corrections`
not a list, or `history` not a string answers **400** with `{"detail": "Bad context field: ..."}`. A field
over 1 MB is also a 400. An absent or blank field behaves exactly as before.

Where it goes:

| stage | use |
|---|---|
| `funasr` engine | the full lexicon, up to `user_context.MAX_HOTWORDS` (500) terms: the `to` side of each correction first, then `hotwords` in the order sent, deduped. The service runs phonetic retrieval over this list against what it actually heard and biases decoding toward only the terms it retrieved -- see `../stt-funasr/README.md`. `history` goes along as the service's preceding-text context |
| Whisper (engine, or fallback when the service is down) | only with `WHISPER_CONTEXT_PROMPT=1` (default off; unmeasured, and Whisper can echo a prompt on silence): the same terms as a short `initial_prompt` (at most 40 terms / 200 characters) |
| LLM correction pass | **not used.** Measured harmful (`debug/stt-eval/ctx_eval/CORRECTION.md`): a text-only correction model has no access to the audio, so it cannot tell "this is a word this user sometimes uses" from "this is the word in this recording" -- every traceable case of the context block changing a word inserted a vocabulary term the speaker did not say. The correction prompt is the original one, unchanged by context |
| `yanyi` engine | ignored |

`history` is used by the `funasr` engine only.

Example:

```bash
curl -H "Authorization: Bearer $TOKEN" -F "file=@clip.m4a" \
  -F 'context={"hotwords":["MiraNote"],"corrections":[{"from":"TJ","to":"Trader Joe'"'"'s"}]}' \
  "http://localhost:8005/transcribe"
```

## LLM configuration

Post-correction is **optional**. Without an LLM key, `/transcribe`
returns raw Whisper output -- no punctuation, possible homophone errors,
no English-typo fixes. With an LLM key, you also get a `corrected_text`
field that has been cleaned up against
[`prompts/correction.txt`](prompts/correction.txt).

Three env vars control the LLM:

| Variable        | Required | Default                                                  | Notes |
|-----------------|----------|----------------------------------------------------------|-------|
| `LLM_API_KEY`   | optional | empty (disables correction)                              | empty -> raw Whisper output only |
| `LLM_BASE_URL`  | optional | `https://dashscope.aliyuncs.com/compatible-mode/v1`      | any OpenAI-compatible endpoint |
| `LLM_MODEL`     | optional | `qwen3.5-flash`                                          | must be served by the configured base URL |

`LLM_BASE_URL` has a real default in code, so overriding only `LLM_MODEL`
leaves the SDK pointed at DashScope with a model it does not serve.

### Why qwen3.5-flash

From `bench_correction.py` (2026-09-05): it corrected 77% of planted errors
against `gemini-2.5-flash`'s 87%, at roughly a tenth of the cost, and was
stable on English input where `qwen-flash` was not -- `qwen-flash` translated
whole English transcripts into Chinese and corrected only 18%.

The 10-point gap is not spread evenly. It is almost entirely one homophone
pair; on every other error type measured, qwen3.5-flash was the better of the
two (92% vs 71%). Two weaknesses to know about before trusting it:

- **One homophone pair: 67% against Gemini's 97%.** It is the most common
  Chinese ASR homophone, and `prompts/correction.txt` has no worked example
  for it. Adding one is the cheapest available quality win -- but it is
  context-dependent, not find-and-replace, so the example has to teach the
  distinction rather than the substitution.
- **It strips stutter repeats.** In 6 of 6 runs it collapsed a doubled word
  into one, though the prompt asks to keep spoken fillers and its own example
  keeps them. That is a change to what the user said, which is worth more
  caution than a missed fix.

Correction requests to any `qwen*` model automatically carry
`enable_thinking: false` (`correction.default_extra_body`), and so does the
startup probe. Qwen3-series models reason by default; correction is not a
reasoning task, thinking tokens bill as output, that is the configuration the
benchmark measured, and some Qwen3 models reject a non-streaming request
outright with thinking on.

Rolling back is one env var -- but see the Gemini note below first.

### Provider examples

Any provider that speaks the OpenAI chat-completions protocol works.
Copy-paste one of the following into your `.env`.

All three values belong to one provider and must be changed together. A key
from one provider against another's base URL is rejected, and the rejection is
invisible from the outside: `/transcribe` still answers 200, with
`correction_status: "failed"` and `corrected_text: null`. The beta ran that way
until 2026-09-15 (issue #73). Confirm a change with one real request and check
`correction_status` before trusting it.

**Aliyun Bailian / DashScope (default)**
```bash
LLM_API_KEY=sk-...
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen3.5-flash
```

Note this sends transcripts to a provider in China. That is a policy decision
that arrived here as a side effect of a cost decision; it deserves its own
call rather than being inherited from this table.

**Gemini** -- the previous default. `gemini-2.5-flash` is retired for newly
issued AI Studio keys and answers 404 `NOT_FOUND`; existing keys still work,
so a rollback may need a Vertex path rather than this one.
```bash
LLM_API_KEY=AIza...
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
LLM_MODEL=gemini-2.5-flash
```

**DeepSeek** (model ids confirmed against `GET /v1/models` on 2026-09-15:
`deepseek-flash`, `deepseek-v4-pro`)
```bash
LLM_API_KEY=sk-...
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-flash
```

**Moonshot**
```bash
LLM_API_KEY=sk-...
LLM_BASE_URL=https://api.moonshot.cn/v1
LLM_MODEL=moonshot-v1-8k
```

**OpenAI**
```bash
LLM_API_KEY=sk-...
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

**Local (vLLM, Ollama via OpenAI shim, etc.)**
```bash
LLM_API_KEY=dummy
LLM_BASE_URL=http://localhost:8001/v1
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
```

## Whisper configuration

| Variable          | Default  | Notes |
|-------------------|----------|-------|
| `WHISPER_MODEL`   | `medium` | `tiny` / `base` / `small` / `medium` / `large` -- larger = slower + more accurate + bigger download |
| `WHISPER_CONTEXT_PROMPT` | off | `1` passes the request's `context` terms to Whisper as `initial_prompt`. Off because the bias is unmeasured on Whisper |

## Endpoints

**`POST /transcribe`** -- multipart audio upload

| Query param | Default | Notes |
|-------------|---------|-------|
| `correct`   | `true`  | if `false`, skip LLM correction even when `LLM_API_KEY` is set |
| `lang`      | `zh`    | one of `zh`, `en`, or `auto`. `zh` is the right choice for Chinese audio **and** for Chinese + English code-switching -- the multilingual model handles inline English. `en` is for pure English audio. `auto` decodes as both and keeps the one Whisper scored higher (mean segment `avg_logprob`) -- for callers who cannot know the speaker's language, like app dictation; it costs a second decode. Whisper's open-set auto-detect stays disabled: on short / noisy clips it misfires (we observed Mandarin classified as Javanese), while the two-way pick cannot leave zh/en. Other values return 422. |

Response:

```json
{
  "language": "zh",
  "raw_text": "...",
  "corrected_text": "...",
  "correction_status": "ok",
  "segments": [{"start": 0.0, "end": 4.2, "text": "..."}]
}
```

`correction_status` is one of:

| Value     | `corrected_text` | When |
|-----------|------------------|------|
| `ok`      | LLM-corrected string | LLM call succeeded |
| `skipped` | `null`               | `correct=false`, or no `LLM_API_KEY`, or `raw_text` is empty, or the self-hosted service answered (`funasr` engine) |
| `failed`  | `null`               | LLM call errored after retries (rate-limit exhausted, quota, network, ...). Server stderr logs the underlying error. |

Clients that just want "best available text" should read `corrected_text
or raw_text`. Clients that care whether the LLM ran should check
`correction_status`.

**`GET /health`**

```json
{"status": "ok", "whisper_model": "medium", "llm_model": "qwen3.5-flash"}
```

`llm_model` is `null` when no LLM key is configured.

## Known POC limitations

- No request auth, no rate limit, no upload size cap -- do not expose to
  the public internet
- Dependencies pinned with lower bounds only
- Single-process; not benchmarked under load
- LLM retry is 3 attempts with linear 45/90s backoff on HTTP 429; other
  errors fail fast and return raw Whisper output

## Acoustic emotion analysis

`/transcribe?with_emotion=true` (default true) and the new `/emotion`
endpoint run a HuggingFace audio-classification model on the uploaded
audio and return a 7-class emotion label (angry, disgust, fear, happy,
neutral, sad, surprise) plus per-class scores.

**Model:** `hughlan1214/Speech_Emotion_Recognition_wav2vec2-large-xlsr-53_240304_SER_fine-tuned2.0`
- ~1.3 GB, auto-downloads to `~/.cache/huggingface/` on first emotion request (one-time, ~30 sec on first call)
- XLSR-53 multilingual backbone; trained on English emotion corpora but the author reports cross-lingual generalisation to Chinese and French (empirical claim, not benchmarked)

**Override the model** via env var `EMOTION_MODEL=<repo-id>`.

**Curl:**

```bash
# Bundled with transcription
curl -s -X POST "http://localhost:8005/transcribe?correct=true&with_emotion=true&lang=en" \
  -F file=@demo_data/en_short.m4a | python3 -m json.tool

# Standalone
curl -s -X POST http://localhost:8005/emotion -F file=@demo_data/en_short.m4a | python3 -m json.tool
```

**Response shape (transcribe with emotion):**

```json
{
  "language": "en", "raw_text": "...", "corrected_text": "...",
  "correction_status": "ok",
  "segments": [...],
  "emotion": {
    "label": "happy", "confidence": 0.83,
    "all_scores": [{"label": "happy", "score": 0.83}, ...]
  },
  "emotion_status": "ok"
}
```

`emotion` is `null` and `emotion_status` is `"failed"` if classification raised; `null` and `"skipped"` if `with_emotion=false`.

## Benchmarking correction models

`bench_correction.py` runs the same correction request the service runs
(`correction.correct_once`, shared with `/transcribe`) against several models
on one corpus of transcripts, and reports latency, token usage and RMB cost
side by side. It changes nothing about the service: the default stays whatever
`LLM_MODEL` says.

It needs only `openai` and `python-dotenv` -- not Whisper, not ffmpeg, because
the correction layer takes text.

```bash
cd poc/voice-to-text
.venv/bin/python bench_correction.py --dry-run                 # config check, no spend
.venv/bin/python bench_correction.py --only zh_01 --repeat 1   # smoke, 1 call per model
.venv/bin/python bench_correction.py --repeat 3                # full matrix
```

Cases come from `test_input/correction_cases.json`; the first run writes an
ASCII template there if the file is missing. That path is git-ignored, so the
corpus may hold Chinese transcripts even though the script may not (org
Rule 3). Results land in `test_output/correction_bench/<timestamp>/`:
`compare.html` is the side-by-side sheet to read, with `summary.csv`,
`results.csv` and `results.jsonl` beside it.

Models live in the `MODELS` registry at the top of the script. The evidence
base is thin -- 29 hand-written cases, not real Whisper output -- so treat the
ordering as a signal and not an SLO.

## Tests

```bash
cd poc/voice-to-text
PYTHONPATH=. .venv/bin/python3 -m pytest tests/ -v
```

`tests/test_correction.py` is offline: it needs neither a network nor Whisper,
and stubs the heavy imports so it runs in a lean venv.
