#!/usr/bin/env bash
# Watchdog run by the systemd user timer f1-autoresume.timer (at login, then every 20 min).
#  - downloader running and logging      -> nothing to do
#  - downloader running but silent >25m  -> treat as hung: stop it, start again
#  - downloader not running              -> start it in tmux (resumes from checkpoint)
#  - data/raw/$DONE_MARKER exists        -> everything downloaded, do nothing
# The downloader itself pauses (and sends a desktop notification) when the F1TV
# token expires, and continues once you sign in again.
set -uo pipefail
cd "$(dirname "$0")/.."

YEARS="2025 2024 2023 2022 2021 2020 2019 2018"
SOURCES="fastf1"
DONE_MARKER=DOWNLOAD_COMPLETE
# A later job (e.g. Phase 1: weather + testing) overrides YEARS/SOURCES/DONE_MARKER here
[[ -f data/raw/autoresume.env ]] && source data/raw/autoresume.env
STALL_MIN=25
PATTERN="^.venv/bin/python -I scripts/download_season"
WLOG=logs/autoresume.log
mkdir -p logs
say() { echo "$(date '+%F %T') $*" >> "$WLOG"; }

if [[ -f "data/raw/$DONE_MARKER" ]]; then
  exit 0
fi

LOG=$(ls -t logs/download_*.log 2>/dev/null | head -1)
if pid=$(pgrep -f "$PATTERN"); then
  [[ -z "$LOG" ]] && exit 0
  age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
  last=$(tr -d '\000' < "$LOG" | grep -av '^\s*$' | tail -1)
  if (( age < STALL_MIN * 60 )) || [[ "$last" == *PAUSED* ]]; then
    exit 0
  fi
  say "downloader pid $pid silent for $((age/60)) min -> restarting"
  kill -INT $pid; sleep 15
  pgrep -f "$PATTERN" >/dev/null && { kill -TERM $(pgrep -f "$PATTERN"); sleep 5; }
fi

say "starting downloader (years: $YEARS)"
# shellcheck disable=SC2086
scripts/run_in_tmux.sh --years $YEARS --sources "$SOURCES" --done-marker "$DONE_MARKER" >> "$WLOG" 2>&1
