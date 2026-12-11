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
# A log is also rotated once its current generation (since the live log was
# last truncated) is older than MAX_DAYS, even under MAX_MB: a sidecar
# <log>.rotated-at marker is touched on every truncate and, the first time a
# log is seen, on this run too, so a pre-existing log does not rotate
# immediately after this flag is deployed. Any rotated generation
# (<log>.N.gz) older than PURGE_DAYS is deleted regardless of MAX_MB/MAX_DAYS,
# so no line survives past PURGE_DAYS.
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
[ -d "$LOG_DIR" ] || { echo "no such directory: $LOG_DIR"; exit 1; }

# uvicorn: INFO:     127.0.0.1:52345 - "GET /health HTTP/1.1" 200 OK
# Only the 200s: a failed check is rare and worth keeping.
HEALTH_LINE='"GET /health HTTP/[0-9.]*" 200 '
LIMIT=$((MAX_MB * 1024 * 1024))
DAY=86400
now=$(date +%s)
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
# GNU stat on the Linux CI runner, BSD stat on macOS (where the beta runs).
# GNU first: BSD rejects -c, while GNU reads "-f %m" as a filesystem query
# and prints the mount point without an error.
mtime() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1"; }
age_days() { echo $(( (now - $(mtime "$1")) / DAY )); }

status=0
for log in "$LOG_DIR"/*.log; do
  [ -f "$log" ] || continue

  # Purge, independent of whether this log rotates below.
  for gz in "$log".[0-9]*.gz; do
    [ -f "$gz" ] || continue
    if [ "$(age_days "$gz")" -ge "$PURGE_DAYS" ]; then
      rm -f "$gz"
      echo "$(stamp) $gz: purged, older than ${PURGE_DAYS}d"
    fi
  done

  marker="$log.rotated-at"
  size=$(wc -c <"$log" | tr -d ' ')
  reason=""
  if [ "$size" -gt "$LIMIT" ]; then
    reason="$size bytes"
  elif [ ! -f "$marker" ]; then
    touch "$marker"
  elif [ "$(age_days "$marker")" -ge "$MAX_DAYS" ]; then
    reason="$(age_days "$marker")d old"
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

  rm -f "$log.$KEEP.gz"
  i=$KEEP
  while [ "$i" -gt 1 ]; do
    prev=$((i - 1))
    [ -f "$log.$prev.gz" ] && mv "$log.$prev.gz" "$log.$i.gz"
    i=$prev
  done
  mv "$log.new.gz" "$log.1.gz"
  : >"$log"
  touch "$marker"
  echo "$(stamp) $log: rotated, $reason"
done
exit "$status"
