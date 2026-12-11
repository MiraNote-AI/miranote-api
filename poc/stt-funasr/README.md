# stt-funasr: self-hosted speech-to-text (Qwen3-ASR + context + phonetic gate)

A FastAPI service that runs Qwen3-ASR-1.7B on this Mac and serves
transcription to the voice-to-text backend over loopback. The backend selects
it with `TRANSCRIBE_ENGINE=funasr` (see `../voice-to-text/README.md`) and falls
back to local Whisper whenever this service cannot answer.

The directory, engine name, env names and launchd label still say "funasr":
they predate the switch from Fun-ASR-Nano to Qwen3-ASR and are kept so the
deployed contract does not change.

## Method

This is "D_new" from the close-the-loop eval (`debug/stt-eval/loop2/RESULT.md`,
design in `debug/stt-eval/CLOSE_LOOP.md`), ported, not re-derived:

1. h0: Qwen3-ASR-1.7B, no context.
2. Retrieval: up to K=20 of the request's hotwords whose phonetic distance
   (toneless pinyin for Chinese, ARPAbet for English, `retrieval.py`) to h0 is
   at most 0.3.
3. h1: Qwen3-ASR again, with the retrieved terms and the last 300 characters
   of `history` (the text already on the page) as context.
4. Gate (`gate.py`): h1 may change h0 only by replacing a span of at most 6
   tokens with one that sounds alike (phone distance <= 0.7). Anything else
   h1 changed -- the context model rewriting what was said -- is dropped.
   A replacement that sounds alike but says something else is dropped too:
   one that adds or removes a negation (n't, not, no, never; bu4, mei2...),
   changes a number (digits or number words, either language) or a pronoun
   (he -> she), or changes only Chinese tones (mai3 "buy" -> mai4 "sell").

   Clips under 1.5 s skip steps 3-4 and keep h0. An empty context (no
   retrieved terms, no history) also keeps h0 without a second decode.
5. Cleanup (`disfluency.py`, rules only), returned as an extra field
   `clean` -- `text` stays the step-4 transcript: pure fillers (en4, e4, a4, um, uh
   and close variants; e2 only as a standalone token) are removed, and an
   immediate repeat of 1-3 tokens ("wo3, wo3 jue2de" / "I I went") keeps
   only the last copy; so does an English word cut off with a dash and
   restarted ("pro- program"). Same rules as the eval's `--clean` scoring
   view (`loop2/score2.py`), except repeats that are words or said on
   purpose are kept: one or two Chinese characters doubled with nothing
   between (gang1gang1, ma1ma1, ling2ling2; yan2jiu1yan2jiu1,
   yi1ge4yi1ge4), "had had", "that that", "bye bye", an interjection said
   three or more times ("no no no", "dui4, dui4, dui4"), and a repeat
   holding a term (a request hotword, or an English word inside Chinese
   text: "AI mode, AI mode"). Discourse words (na4ge, zhe4ge, jiu4shi4) are
   never touched.

There is no LLM pass in this service. K, the threshold, the gate and the
cleanup rules are not to be changed here without a new measurement in that
eval (see Measured below).

## API

`GET /health` -> `{"status": "ok", "engine": "qwen3-asr-1.7b+ctx", "device":
"mps", "rss_mb": 700.0, "peak_rss_mb": 780.0}` (no auth; `status` is
`loading` until the model is warm).

`POST /transcribe` (header `Authorization: Bearer <STT_FUNASR_TOKEN>`),
multipart form:

| field | meaning |
|---|---|
| `file` | audio in any container ffmpeg reads (m4a, wav, webm, mp3...) |
| `hotwords` | optional, repeatable; each value a word, a comma/newline list or a JSON array. The caller's per-user lexicon, up to 500 terms, best first -- retrieval picks the relevant ones |
| `use_default_hotwords` | `false` to skip the shared list when `hotwords` is absent (default `true`) |
| `history` | optional; the text before this recording on the page. Only the last 300 characters are used |
| `language` | accepted and ignored (the method was measured with the model's own language detection) |
| `debug` | `true` adds `retrieved_terms`, `h0` and `h1` -- for the eval harness only, never set by the production API client |

Hotwords and history are used for that request only and never logged.

Response: `{"text", "clean", "engine", "duration_s", "latency_s",
"retrieved", "latencies"}`.

- `text`: the transcript (D_new, step 4).
- `clean`: `text` after the rule cleanup (step 5). voice-to-text returns it
  as `clean_text` next to `raw_text` (= `text`, with no LLM correction).
- `retrieved`: count of hotwords retrieval kept for h1.
- `latencies`: per-stage seconds, e.g. `{"h0": 2.5, "retrieval": 0.05,
  "h1": 2.6, "gate": 0.01}` (short or context-free clips report only `h0`
  and `retrieval`).

Errors carry a machine-readable `detail` (`invalid_token` 401,
`audio_too_small` 422, `undecodable_audio` 422, `audio_too_large` 413,
`audio_too_long` 413 above `STT_FUNASR_MAX_SECONDS`, `transcribe_failed`
500), except busy: when the model stays taken for
`STT_FUNASR_QUEUE_TIMEOUT` seconds the answer is 503 `{"error": "busy"}`,
so the request is not decoded after the caller has given up. voice-to-text
falls back to Whisper on any of these.

Default hotwords live in `hotwords.json`: product terms only (MiraNote,
Mira, TestFlight); anything user-specific comes with the request. The file
is ASCII; a non-ASCII word goes in as a `\uXXXX` escape. These are the retrieval
candidates only when a request has no hotwords of its own. Point
`STT_FUNASR_HOTWORDS_FILE` at another file to override.

## Setup (this Mac, Apple Silicon)

```bash
cd poc/stt-funasr
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python3 -r requirements.txt
.venv/bin/python3 -m nltk.downloader cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng
```

The last line fetches the NLTK data `g2p_en` (phonetic matching) reads, into
`~/nltk_data`. `g2p_en` tries to download the first two itself on import, but
the nltk version these requirements resolve to (3.10) tags with
`averaged_perceptron_tagger_eng`, which nothing else fetches. The service
checks at startup and refuses to start without it, before loading the model;
otherwise every request would fail and voice-to-text would answer from
Whisper.

Create `.env` here (git-ignored; never commit it):

```
STT_FUNASR_TOKEN=<long random string>
```

The first start downloads about 4 GB of weights (cached under
`~/.cache/huggingface`).

## Environment

| variable | default | |
|---|---|---|
| `STT_FUNASR_TOKEN` | none | required; the service refuses to start without it |
| `STT_FUNASR_HOST` | `127.0.0.1` | bind address; only loopback is accepted |
| `STT_FUNASR_PORT` | `8790` | |
| `STT_FUNASR_DEVICE` | `auto` | `auto` tries MPS first and falls back to CPU if MPS is unavailable or fails to load/warm up (logged either way). Or `mps`, `cpu` |
| `STT_FUNASR_HOTWORDS_FILE` | `hotwords.json` | shared default list, used only when a request has no hotwords |
| `STT_FUNASR_MAX_HOTWORDS` | 80 | cap on the shared default list |
| `STT_FUNASR_MAX_REQUEST_HOTWORDS` | 500 | cap on a request's own hotwords before retrieval |
| `STT_FUNASR_RETRIEVAL_K` | 20 | loop2 |
| `STT_FUNASR_RETRIEVAL_THRESHOLD` | 0.3 | loop2 |
| `STT_FUNASR_MAX_BYTES` | 32 MiB | upload ceiling |
| `STT_FUNASR_MAX_SECONDS` | 180 | longest audio accepted; longer answers 413 before the decode |
| `STT_FUNASR_QUEUE_TIMEOUT` | 20 | seconds a request waits for the model before 503 busy; keep it below voice-to-text's `STT_FUNASR_TIMEOUT` (25) |
| `FFMPEG_BIN` | bundled imageio-ffmpeg | |

## Run by hand

```bash
.venv/bin/python3 service.py
```

Loads `.env` from this directory and binds `127.0.0.1:8790`. The model loads
once at startup and stays warm.

## Run as a launchd user agent

```bash
./install_service.sh      # install (or replace) and start
./uninstall_service.sh     # stop and remove
```

`ai.miranote.stt.plist` is a launchd user agent: starts at login, restarts
on crash or `kill`, logs to `service.log` in this directory. An install
from before the rename runs under the label `com.jiachen.miranote-stt-funasr`;
remove it first (`launchctl bootout gui/$(id -u)/com.jiachen.miranote-stt-funasr`
and delete its plist in `~/Library/LaunchAgents`), since both bind port 8790.
`install_service.sh` checks for `.venv` and `.env` first and fills in the
absolute paths before copying the plist into `~/Library/LaunchAgents`.

```bash
launchctl print gui/$(id -u)/ai.miranote.stt   # status
tail -f service.log                             # logs
curl http://127.0.0.1:8790/health               # health
```

Killing the process (`kill <pid>`) is restarted by launchd (`KeepAlive`).
Stopping it (`./uninstall_service.sh`, or just not starting it) makes
`voice-to-text` fall back to local Whisper -- see
`../voice-to-text/README.md`.

## Tests

```bash
.venv/bin/python3 -m pytest tests/ -v
```

Pure-logic coverage for hotword parsing, the context string, which stages a
request runs (the ASR model is faked) and the cleanup rules. Equivalence of
the ported gate with the eval code is checked against the eval caches
(`debug/stt-eval/step2/equiv.py`), not here.

## Measured

2026-12-09, this Mac (Apple Silicon, MPS), over HTTP through this service,
on the loop2 acceptance sets (own TEST 199 clips, old42 42 clips; harness in
`debug/stt-eval/step2/`):

- Fidelity: with the eval's 500-term profiles as `hotwords`, `text` equals
  the loop2 D_new output on 241/241 clips, so every loop2 number holds
  (own TEST MER 8.41, old42 real 3.98). With a 200-term cap, 14 clips
  differed (all through retrieval) and old42 real lost 3 points of entity
  recall -- why both caps are 500.
- `clean` vs `text`, disfluency-insensitive view: MER, B-MER, entity
  recall, insertions and hallucinations equal on every split. Against the
  verbatim reference it costs about 3 MER points, all fillers and repeats
  the reference keeps; 4 net reference tokens lost elsewhere, all false
  starts ("na4ge liu2 na4ge na4ge liu2cheng2").
- Latency, warm, 240 requests: median 1.66 s, p95 5.29 s (clips median
  6.4 s, p95 24 s; real-time factor median 0.25). First request after a
  restart: 5.1 s for a 24 s clip. Restart to healthy: about 15 s.
- Memory: RSS 0.5-0.7 GB idle, 1.05 GB peak, but most of the model lives in
  MPS memory, which RSS does not show: phys_footprint 6.1 GB idle, 6.6 GB
  peak (`footprint <pid>`).

## Benchmark scripts

`bench.py` replays the stt-eval corpus (clips and references are not in this
repo) through the running service over HTTP, with and without the default
hotwords, and prints error rate per bucket plus median and p95 latency:

```bash
.venv/bin/python3 bench.py --eval-dir /path/to/debug/stt-eval --out /path/to/bench_out
```

`ctx_eval.py` runs a leave-one-out personalisation eval over the same corpus:
each clip gets a lexicon and correction pairs built from the OTHER clips'
references, and is decoded with no hotwords, the default hotwords, and the
per-user context (the same words voice-to-text would send). Output goes to
`--out`; nothing is written to the repo.
