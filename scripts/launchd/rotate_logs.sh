#!/bin/bash
# Rotate the beta's launchd logs in place, without restarting anything. Run
# daily by ai.miranote.beta-logrotate; safe to run by hand at any time.
#
# Every *.log in LOG_DIR over MAX_MB is copied aside and truncated
# (copy-truncate). launchd opens StandardOutPath in append mode, and so do
# start_backends.sh and start_tunnel.sh, so the running server keeps writing
# to the same file, now from offset 0, and needs no signal. A writer without
# append mode would go on at its old offset and leave a hole of NULs. A line
# written between the copy and the truncate is lost; that is the price of not
# restarting anything.
#
# Generations are <log>.1.gz (newest) to <log>.KEEP.gz; the oldest is dropped.
#
# Retention (api #161): no line stays on disk PURGE_DAYS (90) days. Each
# generation is dated by the oldest line it can hold, as its mtime:
# - the live log by a sidecar <log>.rotated-at, touched when it is truncated.
#   The first time a log is seen (no marker yet) its lines may be as old as
#   the file, so the marker takes the file's birth time: copy-truncate never
#   makes a new file. Generations it already has take that time too, or
#   1970 when they are older than the file (rotated from an earlier one).
#   Where the system keeps no birth time, 1970: rotate and purge at once;
# - a rotated <log>.N.gz by its live log's marker at rotation.
# A log with lines is rotated once its marker is MAX_DAYS (30) old, or when
# it is over MAX_MB. A generation is deleted at the last daily run before
# its date turns PURGE_DAYS old: the next run may be 25 hours on (a DST
# night). A run that is missed (the Mac was off at 04:00 and stays off)
# delays it.
#
# With --drop-health the uvicorn access lines for a GET /health that answered
# 200 are left out of the copy: the health checks and the watchdog write one
# every few minutes per service and they carry nothing worth keeping.
#
# Usage: rotate_logs.sh LOG_DIR [--max-mb N] [--max-days N] [--purge-days N]
#                               [--keep N] [--drop-health]
set -u -o pipefail

usage() {
  echo "usage: $0 LOG_DIR [--max-mb N] [--max-days N] [--purge-days N]" \
       "[--keep N] [--drop-health]"
  exit 2
}

[ $# -ge 1 ] || usage
LOG_DIR="$1"; shift
MAX_MB=10
MAX_DAYS=30
PURGE_DAYS=90
KEEP=3
DROP_HEALTH=0
while [ $# -gt 0 ]; do
  case "$1" in
    --max-mb) [ $# -ge 2 ] || usage; MAX_MB="$2"; shift 2 ;;
    --max-days) [ $# -ge 2 ] || usage; MAX_DAYS="$2"; shift 2 ;;
    --purge-days) [ $# -ge 2 ] || usage; PURGE_DAYS="$2"; shift 2 ;;
    --keep) [ $# -ge 2 ] || usage; KEEP="$2"; shift 2 ;;
    --drop-health) DROP_HEALTH=1; shift ;;
    *) usage ;;
  esac
done
for n in "$MAX_MB" "$MAX_DAYS" "$PURGE_DAYS" "$KEEP"; do
  case "$n" in ''|*[!0-9]*) usage ;; esac
done
# A live log must be rotated before its lines could need purging.
[ "$PURGE_DAYS" -ge 2 ] && [ "$MAX_DAYS" -le $((PURGE_DAYS - 2)) ] || usage
[ -d "$LOG_DIR" ] || { echo "no such directory: $LOG_DIR"; exit 1; }

# uvicorn: INFO:     127.0.0.1:52345 - "GET /health HTTP/1.1" 200 OK
# Only the 200s: a failed check is rare and worth keeping.
HEALTH_LINE='"GET /health HTTP/[0-9.]*" 200 '
LIMIT=$((MAX_MB * 1024 * 1024))
DAY=86400
MAX_AGE=$((MAX_DAYS * DAY))
PURGE_AT=$((PURGE_DAYS * DAY - 25 * 3600))
now=$(date +%s)
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
# Seconds since 1970. GNU stat on the Linux CI runner, BSD stat on macOS
# (where the beta runs). GNU first: BSD rejects -c, while GNU reads "-f %m"
# as a filesystem query and prints the mount point without an error.
mtime() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1"; }
# Birth time; 0 when the system keeps none (GNU prints 0 or "-").
btime() {
  local b
  b=$(stat -c %W "$1" 2>/dev/null || stat -f %B "$1")
  case "$b" in ''|*[!0-9]*) echo 0 ;; *) echo "$b" ;; esac
}
# Set a file's mtime to $2 seconds, in UTC (GNU date -d, BSD date -r).
set_mtime() {
  local t
  t=$(date -u -d "@$2" +%Y%m%d%H%M.%S 2>/dev/null || date -u -r "$2" +%Y%m%d%H%M.%S)
  TZ=UTC0 touch -t "$t" "$1"
}

status=0
for log in "$LOG_DIR"/*.log; do
  [ -f "$log" ] || continue
  marker="$log.rotated-at"

  if [ ! -f "$marker" ]; then
    born=$(btime "$log")
    for gz in "$log".[0-9]*.gz; do
      [ -f "$gz" ] || continue
      if [ "$(mtime "$gz")" -ge "$born" ]; then set_mtime "$gz" "$born"; else set_mtime "$gz" 0; fi
    done
    set_mtime "$marker" "$born"
  fi

  size=$(wc -c <"$log" | tr -d ' ')
  age=$((now - $(mtime "$marker")))
  reason=""
  if [ "$size" -eq 0 ]; then
    touch "$marker"  # nothing in it to date
  elif [ "$size" -gt "$LIMIT" ]; then
    reason="$size bytes"
  elif [ "$age" -ge "$MAX_AGE" ]; then
    reason="$((age / DAY))d old"
  fi
  [ -n "$reason" ] || continue

  # Copy first: a failed copy leaves the log and every generation as it was.
  # grep exits 1 when every line was a health line; that is not an error.
  # -a: a NUL byte would otherwise make grep print "Binary file ... matches"
  # in place of every line.
  if [ "$DROP_HEALTH" -eq 1 ]; then
    { grep -a -v -e "$HEALTH_LINE" "$log" || [ $? -eq 1 ]; } | gzip >"$log.new.gz"
  else
    gzip -c "$log" >"$log.new.gz"
  fi
  if [ $? -ne 0 ]; then
    rm -f "$log.new.gz"
    echo "$(stamp) $log: copy FAILED, left as it was"
    status=1
    continue
  fi
  touch -r "$marker" "$log.new.gz"

  rm -f "$log.$KEEP.gz"
  i=$KEEP
  while [ "$i" -gt 1 ]; do
    prev=$((i - 1))
    [ -f "$log.$prev.gz" ] && mv "$log.$prev.gz" "$log.$i.gz"
    i=$prev
  done
  mv "$log.new.gz" "$log.1.gz"
  # Before the truncate: every line the log gets from here on is newer.
  touch "$marker"
  : >"$log"
  echo "$(stamp) $log: rotated, $reason"
done

# After rotating, so a copy that is already too old goes in this run; and
# every copy, so one whose log is gone goes too.
for gz in "$LOG_DIR"/*.log.[0-9]*.gz; do
  [ -f "$gz" ] || continue
  gz_age=$((now - $(mtime "$gz")))
  if [ "$gz_age" -ge "$PURGE_AT" ]; then
    rm -f "$gz"
    echo "$(stamp) $gz: purged, its oldest line $((gz_age / DAY))d old"
  fi
done
exit "$status"
