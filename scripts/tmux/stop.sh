#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} != --confirm ]]; then
  echo "Refusing to stop session without --confirm"
  exit 2
fi
tmux kill-session -t h200-gemm

