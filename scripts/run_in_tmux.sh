#!/usr/bin/env bash
# Run the downloader inside tmux session `f1-download`, preventing sleep.
# Usage: scripts/run_in_tmux.sh --years 2026 [--sources jolpica,fastf1]
# Watch:  tmux attach -t f1-download   (detach: Ctrl-b d)
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

if [[ "${1:-}" == "--inner" ]]; then
  shift
  # queue behind any downloader already running (shared Jolpica rate limit)
  while pgrep -f "python -I scripts/download_season.py" >/dev/null; do
    echo "$(date '+%F %T') waiting for running download to finish..."; sleep 60
  done
  systemd-inhibit --what=sleep:idle --who=f1-download --why="F1 data download" \
    .venv/bin/python -I scripts/download_season.py "$@" 2>&1 | tee -a logs/tmux_console.log
  echo "=== download finished (exit ${PIPESTATUS[0]}) at $(date) ===" | tee -a logs/tmux_console.log
  exec bash
fi

ARGS=$(printf '%q ' "$@")
WIN="dl-$(date +%H%M%S)"
if tmux has-session -t f1-download 2>/dev/null; then
  tmux new-window -t f1-download -n "$WIN" "bash scripts/run_in_tmux.sh --inner $ARGS"
else
  tmux new-session -d -s f1-download -n "$WIN" "bash scripts/run_in_tmux.sh --inner $ARGS"
fi
echo "Started in tmux session f1-download (window $WIN). Watch with: tmux attach -t f1-download"
