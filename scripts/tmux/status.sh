#!/usr/bin/env bash
set -euo pipefail
tmux list-windows -t h200-gemm
tmux list-panes -a -F '#S:#I.#P #{pane_current_command} #{pane_current_path}' | grep '^h200-gemm:'

