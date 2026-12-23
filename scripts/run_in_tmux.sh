#!/usr/bin/env bash
# Run the downloader inside tmux session `f1-download`, preventing sleep.
# Usage: scripts/run_in_tmux.sh --years 2026 [--sources jolpica,fastf1]
#        SCRIPT=scripts/download_fia.py scripts/run_in_tmux.sh --years 2026 2025
# Watch:  tmux attach -t f1-download   (detach: Ctrl-b d)
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

if [[ "${1:-}" == "--inner" ]]; then
  shift
  # queue behind any downloader already running (shared Jolpica rate limit)
  while [[ -z "${SCRIPT:-}" ]] && pgrep -f "python -I scripts/download_season.py" >/dev/null; do
    echo "$(date '+%F %T') waiting for running download to finish..."; sleep 60
  done
  # Closing the lid keeps the machine awake ONLY on mains power. On battery the
  # normal lid behaviour applies, so a closed laptop in a bag still suspends.
  on_ac() { grep -qs 1 /sys/class/power_supply/A*/online; }
  (
    hold=""
    trap '[[ -n "$hold" ]] && kill "$hold" 2>/dev/null; exit 0' TERM INT HUP
    while true; do
      if on_ac; then
        if [[ -z "$hold" ]]; then
          systemd-inhibit --what=handle-lid-switch --who=f1-download-lid \
            --why="F1 download on mains power" sleep infinity & hold=$!
        fi
      elif [[ -n "$hold" ]]; then
        kill "$hold" 2>/dev/null; hold=""
      fi
      sleep 10 & wait $!
    done
  ) &
  LID_PID=$!
  trap 'kill $LID_PID 2>/dev/null' EXIT
  systemd-inhibit --what=sleep:idle --who=f1-download --why="F1 data download" \
    .venv/bin/python -I "${SCRIPT:-scripts/download_season.py}" "$@" 2>&1 | tee -a logs/tmux_console.log
  echo "=== download finished (exit ${PIPESTATUS[0]}) at $(date) ===" | tee -a logs/tmux_console.log
  kill $LID_PID 2>/dev/null  # exec below would skip the EXIT trap
  [[ "${AUTOCLOSE:-0}" == "1" ]] && exit 0  # scheduled jobs: close the window when done
  exec bash
fi

ARGS=""; [[ $# -gt 0 ]] && ARGS=$(printf '%q ' "$@")
WIN="dl-$(date +%H%M%S)"
if tmux has-session -t f1-download 2>/dev/null; then
  tmux new-window -t f1-download -n "$WIN" "SCRIPT=${SCRIPT:-} AUTOCLOSE=${AUTOCLOSE:-0} bash scripts/run_in_tmux.sh --inner $ARGS"
else
  tmux new-session -d -s f1-download -n "$WIN" "SCRIPT=${SCRIPT:-} AUTOCLOSE=${AUTOCLOSE:-0} bash scripts/run_in_tmux.sh --inner $ARGS"
fi
echo "Started in tmux session f1-download (window $WIN). Watch with: tmux attach -t f1-download"
