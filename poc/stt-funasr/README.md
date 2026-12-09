# stt-funasr: self-hosted Fun-ASR-Nano speech-to-text with per-user retrieval

A FastAPI service that runs Fun-ASR-Nano-2512 (+ SenseVoice-Small for
retrieval) on this Mac and serves transcription to the voice-to-text backend
over loopback. The backend selects it with `TRANSCRIBE_ENGINE=funasr` (see
`../voice-to-text/README.md`) and falls back to local Whisper whenever this
service cannot answer.

Why this engine: the 2026-12 bake-off (zh/en code-switching, 72 clips) put
Fun-ASR-Nano at 5.7% mixed error rate on real speech and 3.8% with hotwords,
against 13% for the production Whisper path.

## Method

When a request carries the caller's per-user hotwords (up to ~200 terms),
this runs the retrieval-then-bias method from `debug/stt-eval/SOLUTION.md`
(a replication of the Fun-ASR report, 2509.12508, and CTC-assisted contextual
ASR, 2411.06437 -- not our invention, ported verbatim):

1. Pass 1: Fun-ASR-Nano, no hotwords, plus SenseVoice-Small (a second
   hypothesis source; the public Nano checkpoint ships without usable CTC
   weights, so this replaces the CTC branch the papers retrieve against).
2. Retrieval: keep up to K=20 of the request's hotwords whose phonetic
   distance (toneless pinyin for Chinese, ARPAbet for English, see
   `retrieval.py`) to the union of the two pass-1 hypotheses is at most 0.3.
3. Pass 2: Fun-ASR-Nano again, hotwords = the retrieved terms only. Greedy
   decoding, no `repetition_penalty` (damages Chinese ASR), `max_length`
   bounded by audio duration.
4. Fallback: if pass 2 fails a Whisper-style hallucination check
   (`hallucination_guard.py` -- gzip compression ratio > 2.4, or more than
   4x pass 1's length), pass 1's text is returned instead.

When a request carries no hotwords, it runs one pass with the shared default
list only -- unchanged from before this method existed.

See `debug/stt-eval/SOLUTION.md` and
`debug/stt-eval/rep1_ctc_retrieval/RESULT_final.md` for the evidence and the
measured numbers; K, the threshold, and the decoding config are not to be
changed here without a new measurement in that eval.

## API

`GET /health` -> `{"status": "ok", "engine": "...", "device": "mps",
"peak_rss_mb": 1234.5}` (no auth; `status` is `loading` until both models
are warm).

`POST /transcribe` (header `Authorization: Bearer <STT_FUNASR_TOKEN>`),
multipart form:

| field | meaning |
|---|---|
| `file` | audio in any container ffmpeg reads (m4a, wav, webm, mp3...) |
| `hotwords` | optional, repeatable; each value a word, a comma/newline list or a JSON array. The caller's per-user lexicon -- retrieval picks the relevant terms, see Method above |
| `use_default_hotwords` | `false` to skip the shared list when `hotwords` is absent (default `true`) |
| `language` | optional hint passed to the model; leave unset for zh/en code-switching |
| `debug` | `true` adds `retrieved_terms` (the actual retrieved words) to the response -- for the eval harness only, never set by the production API client |

Response: `{"text", "engine", "duration_s", "latency_s", "retrieved",
"fallback", "latencies"}`.

- `retrieved`: count of hotwords retrieval kept for pass 2 (0 when the
  request had no hotwords).
- `fallback`: true when the hallucination guard substituted pass 1's text.
- `latencies`: per-pass seconds, e.g. `{"pass1": 0.9, "sensevoice": 0.4,
  "pass2": 1.1}` (no-hotwords requests report only `{"pass1": ...}`).
- `retrieved_terms` (only with `debug=true`): the retrieved words themselves.

Errors carry a machine-readable `detail` (`invalid_token` 401,
`audio_too_small` 422, `undecodable_audio` 422, `audio_too_large` 413,
`transcribe_failed` 500).

Default hotwords live in `hotwords.json` (ASCII file, non-ASCII words are
`\uXXXX` escapes so the repo stays CJK-free). Keep it short and generic;
per-user words belong in the request. Point `STT_FUNASR_HOTWORDS_FILE` at
another file to override.

## Setup (this Mac, Apple Silicon)

```bash
cd poc/stt-funasr
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python3 -r requirements.txt
```

Create `.env` here (git-ignored; never commit it):

```
STT_FUNASR_TOKEN=<long random string>
```

The first start downloads about 2 GB of weights (cached under
`~/.cache/huggingface`).

## Environment

| variable | default | |
|---|---|---|
| `STT_FUNASR_TOKEN` | none | required; the service refuses to start without it |
| `STT_FUNASR_HOST` | `127.0.0.1` | bind address; only loopback is accepted -- this service is local-only on this Mac |
| `STT_FUNASR_PORT` | `8790` | |
| `STT_FUNASR_DEVICE` | `auto` | `auto` tries MPS first, falls back to CPU if MPS is unavailable or fails to load/warm up (logged either way). Or force one explicitly: `mps`, `cpu` |
| `STT_FUNASR_HOTWORDS_FILE` | `hotwords.json` | shared default list, used only when a request has no hotwords |
| `STT_FUNASR_MAX_HOTWORDS` | 80 | cap on the shared default list |
| `STT_FUNASR_MAX_REQUEST_HOTWORDS` | 200 | cap on a request's own hotwords before retrieval |
| `STT_FUNASR_RETRIEVAL_K` | 20 | RESULT_final.md |
| `STT_FUNASR_RETRIEVAL_THRESHOLD` | 0.3 | RESULT_final.md |
| `STT_FUNASR_MAX_BYTES` | 32 MiB | upload ceiling |
| `FFMPEG_BIN` | bundled imageio-ffmpeg | |

## Run by hand

```bash
.venv/bin/python3 service.py
```

Loads `.env` from this directory, binds `127.0.0.1:8790`. Models load once
at startup and stay warm; a cold start (weights + warm-up decode on both
models) takes about a minute.

## Run as a launchd user agent

```bash
./install_service.sh      # install (or replace) and start
./uninstall_service.sh     # stop and remove
```

`com.jiachen.miranote-stt-funasr.plist` follows this Mac's other personal
launchd agents (`~/Library/LaunchAgents/com.jiachen.*.plist`): starts at
login, restarts on crash or `kill`, logs to `service.log` in this directory.
`install_service.sh` checks for `.venv` and `.env` first and fills in the
absolute paths before copying the plist into `~/Library/LaunchAgents`.

```bash
launchctl print gui/$(id -u)/com.jiachen.miranote-stt-funasr   # status
tail -f service.log                                            # logs
curl http://127.0.0.1:8790/health                               # health
```

Killing the process (`kill <pid>`) is restarted by launchd (`KeepAlive`).
Stopping it (`./uninstall_service.sh`, or just not starting it) makes
`voice-to-text` fall back to local Whisper -- see
`../voice-to-text/README.md`.

## Tests

```bash
.venv/bin/python3 -m pytest tests/ -v
```

Pure-logic coverage for hotword parsing/merging, the duration bound, and which
pipeline branch a request takes (no model loading -- `run_nano` and
`run_sensevoice` are monkeypatched).

## Benchmark

`bench.py` replays the stt-eval corpus (clips and references are not in this
repo) through the running service over HTTP, with and without the default
hotwords, and prints error rate per bucket plus median and p95 latency:

```bash
.venv/bin/python3 bench.py --eval-dir /path/to/debug/stt-eval --out /path/to/bench_out
```

`ctx_eval.py` runs a leave-one-out personalisation eval over the same corpus:
each clip gets a lexicon and correction pairs built from the OTHER clips'
references, and is decoded with no hotwords, the default hotwords, and the
per-user context (the same words voice-to-text would send). Needs `jieba`
(`uv pip install --python .venv/bin/python3 jieba`). Output goes to `--out`,
nothing is written to the repo.
