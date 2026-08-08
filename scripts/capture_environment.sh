#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${1:-$PROJECT_ROOT/results/environment}
mkdir -p "$OUT"
nvidia-smi -q > "$OUT/nvidia-smi-q.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,pstate,temperature.gpu,power.draw,clocks.sm,clocks.mem --format=csv > "$OUT/gpu.csv"
nvcc --version > "$OUT/nvcc.txt"
ncu --version > "$OUT/ncu.txt"
git -C "$PROJECT_ROOT" rev-parse HEAD > "$OUT/git-sha.txt"
cmake --version > "$OUT/cmake.txt"

