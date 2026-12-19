# Beta services under launchd

Everything the beta needs on the Mac runs as a LaunchAgent in the user's
GUI session: it starts at login and launchd restarts it when it dies.

| Job | Runs | Installed by |
| --- | --- | --- |
| `ai.miranote.beta-tunnel` | cloudflared for the five `beta-*.miranote.app` hostnames | `install_tunnel_service.sh` |
| `ai.miranote.beta-text` | text-clean-expand on 127.0.0.1:8001 | `install_backend_services.sh` |
| `ai.miranote.beta-image` | image-generation on 127.0.0.1:8002 | `install_backend_services.sh` |
| `ai.miranote.beta-chat` | chatbot on 127.0.0.1:8003 | `install_backend_services.sh` |
| `ai.miranote.beta-voice` | voice-to-text on 127.0.0.1:8005 | `install_backend_services.sh` |
| `ai.miranote.beta-collections` | photo-collections on 127.0.0.1:8006 | `install_backend_services.sh` |
| `ai.miranote.beta-accounts` | the accounts service (`poc/accounts/run.sh`) on 127.0.0.1:8007 | by hand, see Accounts below |
| `ai.miranote.beta-healthcheck` | one curl at login that records whether all of the above answer | `install_backend_services.sh` |
| `ai.miranote.beta-watchdog` | every 2 min, restarts a backend whose `/health` stopped answering | by hand, see below |
| `ai.miranote.beta-logrotate` | daily at 04:00, rotates every log in `logs/beta` over 10 MB or holding lines 30 days old, deletes every line before it is 90 days old | by hand, see below |

Every server is wrapped in `caffeinate -s`, so the Mac stays awake (on AC
power) for as long as any of them runs. The plists are generated from the
templates in this directory into `~/Library/LaunchAgents`; edit the
template, never the installed copy, and re-run the install script.

## Operating it

`D=gui/$(id -u)` below.

- **Status:** `scripts/status_backends.sh` -- job state, pid, restart
  count, last exit code, loopback and public `/health`. One job in detail:
  `launchctl print $D/ai.miranote.beta-image`.
- **Logs:** `logs/beta/<name>-service.log`, `logs/beta/healthcheck.log`
  (one record per login), `logs/beta/watchdog.log` (every failed check and
  restart), `logs/beta/logrotate.log`. `logs/beta/<name>.log` belongs to the
  hand-started script, not to launchd. Rotated copies are
  `<log>.1.gz` (newest) to `<log>.3.gz`; read one with `gzcat`.
- **Restart one service:** `launchctl kickstart -k $D/ai.miranote.beta-<name>`.
  Image takes about 15 s to answer again, the others a few seconds.
- **Stop one until the next login:** `launchctl bootout $D/ai.miranote.beta-<name>`;
  start it again with
  `launchctl bootstrap $D ~/Library/LaunchAgents/ai.miranote.beta-<name>.plist`.
- **New code:** pull, then `kickstart -k` each service that changed. If
  `vision_bench.swift` changed, re-run `scripts/install_backend_services.sh`
  instead: it rebuilds the helper and restarts the services one at a time.
- **Turn autostart off:** `scripts/disable_backend_services.sh`. It boots
  the jobs out and runs `launchctl disable` on each, which survives reboot.
  The plists stay where they are.
- **Back to the manual script:** `scripts/disable_backend_services.sh`,
  then `scripts/start_backends.sh`. While any backend job is loaded,
  `start_backends.sh` and `stop_backends.sh` refuse to run, because killing
  a launchd server only makes launchd start it again.
- **Back to launchd:** `scripts/install_backend_services.sh`. Run it with
  `--preflight` first after changing a template: that loads the same jobs on
  port + 10000, waits for `/health` and removes them, without touching the
  live servers.

## Watchdog and log rotation

`watchdog.sh` (api #102) calls each backend's loopback `/health` with a
10 s limit. After 3 failed checks in a row it runs `launchctl kickstart -k`
on that job. It leaves a service alone while it is not loaded, while
launchd has no pid for it, and for 180 s after its process started. It
restarts each service at most twice an hour, because every start of image,
voice and collections makes paid probe calls; past that it only logs. It
calls nothing but `/health`. Counters live in `logs/beta/watchdog-state/`;
delete that directory to reset them.

`rotate_logs.sh` (api #101) copies every `logs/beta/*.log` over 10 MB to
`<log>.1.gz`, without the `GET /health` access lines that answered 200,
and truncates the original in place. launchd and the hand-started scripts
both write the logs in append mode, so nothing is restarted. Three
generations are kept.

Retention (api #161, miranote-web #13's privacy policy): no log line stays
on disk 90 days (`--purge-days`). The logs' lines carry no reliable date,
so the script dates each file by the oldest line it can hold, kept as the
file's mtime:

- The live log: `<log>.rotated-at`, touched when the log is truncated. A
  log that has lines is also rotated once that is 30 days old
  (`--max-days`), so the live log holds no line much older than 31 days.
- A rotated `<log>.N.gz`: its log's `.rotated-at` at the time of the
  rotation, not the time of the rotation.
- The first run that sees a log (no `.rotated-at` yet, as on the first run
  after this was deployed): the log file's birth time. Copy-truncate never
  makes a new file, so no line in it is older than that. On a host whose
  logs were never rotated, that first run rotates every log made more than
  30 days earlier, and at once deletes the copy of every one made more
  than 88 days earlier, whole: its recent lines too. A `<log>.N.gz` made before
  this version gets the same date, or 1970 when it is older than the log
  file. Without a birth time from the system, 1970.

A copy is deleted at the last daily run before its date turns 90 days
old: at 88 days and 23 hours, since the next run may be 25 hours on over a
daylight-saving night. So every line is gone before it is 90 days old (a
line written just after a rotation at 88 to 90 days, later ones younger).
That holds while the job runs every day: a Mac asleep at 04:00 runs it on
wake, one that is off skips that day. `--max-days` must be at least two
less than `--purge-days`.

Counts made from these logs (requests by route, status and day) can still
be made from the `.gz` copies until they are deleted: a copy leaves out
only the `/health` access lines that answered 200.

Both run from this checkout and are installed by hand. The flags in the
plist templates set the limits; edit the template and install again to
change them. Tests: `python3 -m pytest tests/test_beta_launchd.py` runs
both scripts against fake logs, fake servers and a fake `launchctl`.

Install, from the repository root (re-running it is an upgrade):

```bash
D=gui/$(id -u)
S=$PWD/scripts/launchd
L=$PWD/logs/beta
A=~/Library/LaunchAgents
for j in watchdog logrotate; do
  sed -e "s|__SCRIPTS__|$S|g" -e "s|__LOGS__|$L|g" \
    $S/ai.miranote.beta-$j.plist.template >$A/ai.miranote.beta-$j.plist
  plutil -lint $A/ai.miranote.beta-$j.plist
  launchctl bootout $D/ai.miranote.beta-$j 2>/dev/null
  launchctl bootstrap $D $A/ai.miranote.beta-$j.plist
done
```

Check: `launchctl print $D/ai.miranote.beta-watchdog`, and run either one
now with `launchctl kickstart $D/ai.miranote.beta-logrotate`.

Uninstall:

```bash
D=gui/$(id -u)
for j in watchdog logrotate; do
  launchctl bootout $D/ai.miranote.beta-$j
  rm ~/Library/LaunchAgents/ai.miranote.beta-$j.plist
done
```

Going back to the manual script needs nothing here: the watchdog skips
a job that is not loaded.

## Accounts

`ai.miranote.beta-accounts` runs `poc/accounts/run.sh` (loopback, port
8007, uvicorn's access log off) from `ai.miranote.beta-accounts.plist.template`.
It is installed by hand, not by `install_backend_services.sh`, whose
preflight would start a second copy against the production database. It
needs `poc/accounts/.venv`, `poc/accounts/.env` and a migrated database
first (`poc/accounts/README.md`, Setup and Deploy). From the repository root:

```bash
D=gui/$(id -u)
A=~/Library/LaunchAgents
sed -e "s|__API_ROOT__|$PWD|g" -e "s|__LOGS__|$PWD/logs/beta|g" \
  scripts/launchd/ai.miranote.beta-accounts.plist.template >$A/ai.miranote.beta-accounts.plist
plutil -lint $A/ai.miranote.beta-accounts.plist
launchctl bootstrap $D $A/ai.miranote.beta-accounts.plist
curl -s 127.0.0.1:8007/health    # {"status":"ok","db":"ok"}
```

The watchdog checks it with the other backends (`BETA_WATCH_EXTRA` in
`beta_services.sh`), on `/.well-known/jwks.json` rather than `/health`:
`/health` runs `SELECT 1` on Neon, and a check every 2 minutes would keep
the database's compute from ever suspending. Its log is
`logs/beta/accounts-service.log`, one JSON line per request. Stop it with
`launchctl bootout $D/ai.miranote.beta-accounts`; the AI services keep
serving the beta token while it is down (`METER_BETA_TOKENS` off), and
answer signed-in calls 503 `accounts_unavailable`.

## Limits

- Nothing starts until someone logs in. FileVault is on, so after any
  reboot -- power loss, a crash, an update -- the beta is down until the
  password is typed at the Mac.
- The health check records; it does not alert. The watchdog restarts a
  hung server, but no one hears about it outside `watchdog.log`, and after
  two restarts in an hour a server that keeps hanging stays down until
  the hour is up.
- A line a service writes in the instant between rotation's copy and its
  truncate is lost.
