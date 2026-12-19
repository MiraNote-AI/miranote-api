#!/bin/bash
# Stop and remove the stt-funasr launchd user agent.
#
#   ./uninstall_service.sh
set -euo pipefail

LABEL="ai.miranote.stt"
PLIST_DST="$HOME/Library/LaunchAgents/$LABEL.plist"

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
rm -f "$PLIST_DST"

echo "Uninstalled $LABEL."
