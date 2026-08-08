#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SESSION=h200-gemm
mkdir -p "$ROOT/logs/tmux"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "$SESSION already exists"
  exit 0
fi
tmux new-session -d -s "$SESSION" -n 00-control -c "$ROOT"
for window in 01-fp32 02-bf16 03-ncu 04-report; do
  tmux new-window -t "$SESSION" -n "$window" -c "$ROOT"
done
for window in 00-control 01-fp32 02-bf16 03-ncu 04-report; do
  tmux pipe-pane -t "$SESSION:$window" -o "cat >> '$ROOT/logs/tmux/$window.log'"
done
tmux send-keys -t "$SESSION:00-control" "clear; echo 'H200 GEMM Lab'; echo '$ROOT'; git status --short" C-m
tmux select-window -t "$SESSION:00-control"
tmux list-windows -t "$SESSION"

