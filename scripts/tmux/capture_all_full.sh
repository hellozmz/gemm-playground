#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
source "$ROOT/scripts/common.sh"
require_command tmux

TRACK=${1:-all}
case "$TRACK" in
  all|fp32|bf16) ;;
  *) die "usage: $0 [all|fp32|bf16]" ;;
esac

SESSION=${NCU_TMUX_SESSION:-ncu-source-recapture}
if tmux has-session -t "$SESSION" 2>/dev/null; then
  die "tmux session already exists: $SESSION (attach with: tmux attach -t $SESSION)"
fi

tmux new-session -d -s "$SESSION" -n ncu -c "$ROOT"
tmux send-keys -t "$SESSION:ncu" \
  "./scripts/ncu/capture_all_full.sh $(printf '%q' "$TRACK"); exec bash" C-m

echo "started tmux session: $SESSION"
echo "attach: tmux attach -t $SESSION"
echo "status: tmux capture-pane -pt $SESSION -S -80"
