# Deploying the self-hosted STT service on another Mac

A runbook for moving `stt-funasr` (Qwen3-ASR-1.7B behind FastAPI, see
README.md) from Jason's Mac to the machine that runs the beta backends.
Written for issue #170. README.md stays the reference for the method, the
API and every environment variable; this file is only the order of steps.

## What you get

- One extra local service on `127.0.0.1:8790`, loopback only, token
  protected. `voice-to-text` calls it for every `/transcribe` and falls back
  to its local Whisper when it is down, so a broken STT service is degraded
  quality, not an outage.
- About 4.4 GB of model weights on disk (`~/.cache/huggingface`), downloaded
  once on first start.
- Memory: 6.4 GB physical footprint while warm (6.6 GB peak), of which
  5.5 GB is unified GPU memory holding the model; `/health` reports only
  the CPU-side RSS, so its `rss_mb` understates this. Measured 2026-12-12
  with `footprint -p <pid>` on a 32 GB Mac next to the five beta backends.
  An 8 GB Mac cannot hold this: macOS alone uses about 3 GB, so the model
  would live in swap and every request would page it back in. Keep the
  service on Jason's Mac, or run it alone on a 16 GB or larger machine,
  until a GPU host is chosen.
- Latency: a 10 s clip answers in about 2.5 s without context and about
  5 s with hotwords and history (two decodes), on an M-series GPU.

## 0. Prerequisites

- Apple Silicon Mac with macOS 14 or newer (MPS). Intel or Linux work on
  CPU with `STT_FUNASR_DEVICE=cpu`, several times slower; not measured.
- `uv` (`brew install uv`). ffmpeg is bundled through `imageio-ffmpeg`, no
  Homebrew ffmpeg needed for this service.
- The `miranote-api` checkout at `dev`, same one the beta backends run from.
- Disk: 6 GB free (weights plus the venv).

## 1. Create the venv

```bash
cd poc/stt-funasr
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python3 -r requirements.txt
```

The pins (torch 2.15, qwen-asr 0.0.6, transformers 4.57.6) are the ones the
quality numbers were measured with. Do not upgrade them without rerunning
the eval in `debug/stt-eval`.

## 2. Configure

Create `poc/stt-funasr/.env` (gitignored):

```
STT_FUNASR_TOKEN=<long random string>
```

Make the token with `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`.
Everything else has a default (README.md, Environment). Leave
`STT_FUNASR_HOST` at `127.0.0.1`: the service refuses any other bind.

## 3. First start, by hand

```bash
.venv/bin/python3 service.py
```

The first start downloads the weights; allow 5-15 minutes depending on the
connection. `/health` answers `{"status":"loading"}` until the model is
warm, then `ok` with `"device":"mps"`. If it says `"device":"cpu"` on an
Apple Silicon Mac, the MPS load failed: read the log line above it before
going on.

Smoke test from another shell, with any short m4a or wav:

```bash
curl -H "Authorization: Bearer $STT_FUNASR_TOKEN" -F file=@clip.m4a \
  http://127.0.0.1:8790/transcribe
```

Expect `text`, `clean`, `engine: "qwen3-asr-1.7b+ctx"` and `latencies`.
Stop the hand-started process with Ctrl-C before step 4.

## 4. Run it under launchd

```bash
./install_service.sh
```

Installs `com.jiachen.miranote-stt-funasr` (label to be renamed
`ai.miranote.stt` in #165) into `~/Library/LaunchAgents`: starts at login,
restarts on crash, logs to `poc/stt-funasr/service.log`.

```bash
launchctl print gui/$(id -u)/com.jiachen.miranote-stt-funasr | grep -E 'state|pid'
tail -f service.log
curl http://127.0.0.1:8790/health
```

The machine must stay logged in (GUI session), same as the other beta
backends. `./uninstall_service.sh` stops and removes it.

## 5. Point voice-to-text at it

In `poc/voice-to-text/.env`:

```
TRANSCRIBE_ENGINE=funasr
STT_FUNASR_URL=http://127.0.0.1:8790
STT_FUNASR_TOKEN=<the same token as in step 2>
STT_FUNASR_TIMEOUT=25
```

Restart voice-to-text so it rereads the file:

```bash
launchctl kickstart -k gui/$(id -u)/ai.miranote.beta-voice
```

Then `curl http://127.0.0.1:8005/health` must show `"funasr": "ok"`.
voice-to-text refuses to start with `TRANSCRIBE_ENGINE=funasr` and no URL or
token, so a typo here shows up as the voice backend not coming back; check
`logs/beta/voice.log`.

End-to-end check through the API, with the beta token:

```bash
curl -H "Authorization: Bearer $BETA_TOKEN" -F file=@clip.m4a \
  http://127.0.0.1:8005/transcribe
```

`engine` is `funasr` and `fallback_from` is `null`. Stop the STT service
once (`launchctl kill SIGTERM gui/$(id -u)/com.jiachen.miranote-stt-funasr`
pauses it for a few seconds) and repeat: `engine` becomes `whisper`,
`fallback_from` is `"funasr"`. That is the fallback working.

## 6. Day to day

- Logs: `poc/stt-funasr/service.log` (not rotated by
  `scripts/launchd/rotate_logs.sh` yet; it grows slowly, one line per
  request).
- Upgrade after a `git pull` that touched `poc/stt-funasr`:
  `uv pip install --python .venv/bin/python3 -r requirements.txt` if
  requirements changed, then `./install_service.sh` again (it reloads the job).
- Shared hotwords: `hotwords.json` in this directory; changes need a service
  restart.
- The watchdog (`scripts/launchd/watchdog.sh`) does not know this service;
  launchd's `KeepAlive` is the only restart. If `/health` stops answering
  while the process is alive, `launchctl kickstart -k` it.

## Open at beta

Where this runs at beta is undecided (#170): Jason's Mac over the tunnel,
the backend machine, or a GPU host (credits research in the MiraNote root,
`research_notes/startup-credits-2026-12.md`). The steps above are the same
on any Mac; a Linux GPU host needs a CUDA torch pin and its own service
file, not written yet.
