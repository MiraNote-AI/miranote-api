#!/bin/bash
# Install (or replace) the stt-funasr launchd user agent and start it.
#
#   ./install_service.sh
#
# Requires .venv (see README.md Setup) and .env with STT_FUNASR_TOKEN set in
# this directory. Logs go to service.log here.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
LABEL="com.jiachen.miranote-stt-funasr"
PLIST_SRC="$HERE/$LABEL.plist"
PLIST_DST="$HOME/Library/LaunchAgents/$LABEL.plist"
PYTHON="$HERE/.venv/bin/python3"
LOG="$HERE/service.log"

if [ ! -x "$PYTHON" ]; then
  echo "Missing $PYTHON -- set up the venv first, see README.md Setup." >&2
  exit 1
fi
if [ ! -f "$HERE/.env" ] || ! grep -q '^STT_FUNASR_TOKEN=' "$HERE/.env"; then
  echo "Missing $HERE/.env with STT_FUNASR_TOKEN=<token> -- see README.md Setup." >&2
  exit 1
fi

mkdir -p "$HOME/Library/LaunchAgents"
sed \
  -e "s|__PYTHON__|$PYTHON|g" \
  -e "s|__SERVICE__|$HERE/service.py|g" \
  -e "s|__WORKDIR__|$HERE|g" \
  -e "s|__LOG__|$LOG|g" \
  "$PLIST_SRC" > "$PLIST_DST"

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST_DST"
launchctl enable "gui/$(id -u)/$LABEL"
launchctl kickstart -k "gui/$(id -u)/$LABEL"

echo "Installed and started $LABEL."
echo "Logs: $LOG"
echo "Health: curl http://127.0.0.1:8790/health"
