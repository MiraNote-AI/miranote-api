# stt-funasr: self-hosted Fun-ASR-Nano speech-to-text

A small FastAPI service that runs Fun-ASR-Nano-2512 on a GPU box and serves
transcription to the voice-to-text backend over the tailnet. The backend
selects it with `TRANSCRIBE_ENGINE=funasr` (see `../voice-to-text/README.md`)
and falls back to local Whisper whenever this service cannot answer.

Why this engine: the 2026-12 bake-off (zh/en code-switching, 72 clips) put
Fun-ASR-Nano at 5.7% mixed error rate on real speech and 3.8% with hotwords,
against 13% for the production Whisper path.

## API

`GET /health` -> `{"status": "ok", "engine": "...", "device": "cuda:0"}`
(no auth; `status` is `loading` until the model is warm).

`POST /transcribe` (header `Authorization: Bearer <STT_FUNASR_TOKEN>`),
multipart form:

| field | meaning |
|---|---|
| `file` | audio in any container ffmpeg reads (m4a, wav, webm, mp3...) |
| `hotwords` | optional, repeatable; each value a word, a comma/newline list or a JSON array. Merged after the default list |
| `use_default_hotwords` | `false` to skip the shared list (default `true`) |
| `language` | optional hint passed to the model; leave unset for zh/en code-switching |

Response: `{"text", "engine", "duration_s", "latency_s"}`. Errors carry a
machine-readable `detail` (`invalid_token` 401, `audio_too_small` 422,
`undecodable_audio` 422, `audio_too_large` 413, `transcribe_failed` 500).

Default hotwords live in `hotwords.json` (ASCII file, non-ASCII words are
`\uXXXX` escapes so the repo stays CJK-free). Keep it short and generic;
per-user words belong in the request. Point `STT_FUNASR_HOTWORDS_FILE` at
another file to override.

## Setup (Windows, NVIDIA GPU)

Everything stays on `D:`.

```powershell
cd poc\stt-funasr
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Create `.env` here (git-ignored; never commit it):

```
STT_FUNASR_TOKEN=<long random string>
STT_FUNASR_HOST=100.90.84.34
STT_FUNASR_PORT=8790
HF_HOME=D:\Apps\cache\hf
```

The first start downloads about 2 GB of weights into `HF_HOME`.

## Environment

| variable | default | |
|---|---|---|
| `STT_FUNASR_TOKEN` | none | required; the service refuses to start without it |
| `STT_FUNASR_HOST` | `100.90.84.34` | bind address, the Tailscale IP. `0.0.0.0` and `::` are refused |
| `STT_FUNASR_PORT` | `8790` | |
| `STT_FUNASR_DEVICE` | `cuda:0` | |
| `STT_FUNASR_HOTWORDS_FILE` | `hotwords.json` | |
| `STT_FUNASR_MAX_HOTWORDS` | 80 | total hotwords per decode (caller's first, defaults fill); more is slower |
| `STT_FUNASR_MAX_BYTES` | 32 MiB | upload ceiling |
| `FFMPEG_BIN` | bundled imageio-ffmpeg | |

## Run by hand

```powershell
powershell -ExecutionPolicy Bypass -File run_service.ps1
```

`run_service.ps1` loads `.env`, waits for the Tailscale IP to exist (Tailscale
can come up after boot), starts `service.py`, and relaunches it 10 s after any
exit. Logs: `logs\service.log`. GPU use is about 3.4 GB resident.

## Autostart

```powershell
powershell -ExecutionPolicy Bypass -File install_task.ps1             # install/replace
powershell -ExecutionPolicy Bypass -File install_task.ps1 -Uninstall  # remove
```

Task `MiraNote-STT-FunASR`:

- **Run elevated** for the intended setup: runs as SYSTEM **at boot, no login
  needed**, and adds a firewall rule opening TCP 8790 to `100.64.0.0/10`
  (the tailnet) only.
- Run non-elevated and it falls back to the current user **at logon** with no
  firewall rule. Fine on a PC that auto-logs-on, but it is not boot-without-login.
- Restart behaviour: the launcher relaunches python if it dies; Task Scheduler
  restarts the task on failure (1 min, up to 999 times); an independent
  5-minute watchdog trigger starts the task again if it was ended. Overlapping
  starts are ignored, and a new launcher first clears a stale service process.

## Benchmark

`bench.py` replays the stt-eval corpus (clips and references are not in this
repo) through the running service over HTTP, with and without the default
hotwords, and prints error rate per bucket plus median and p95 latency:

```powershell
$env:STT_FUNASR_TOKEN = "<token>"
.venv\Scripts\python.exe bench.py --eval-dir D:\path\to\stt-eval --out D:\path\to\bench_out
```

`ctx_eval.py` runs a leave-one-out personalisation eval over the same corpus:
each clip gets a lexicon and correction pairs built from the OTHER clips'
references, and is decoded with no hotwords, the default hotwords, and the
per-user context (the same words voice-to-text would send). Needs `jieba`
(`uv pip install jieba`). Output goes to `--out`, nothing is written to the repo.
