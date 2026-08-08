#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODE=${1:-basic}
OUT="$ROOT/results/ncu/bf16/v06_pipeline4/8192x8192x8192/$MODE"
exec "$ROOT/scripts/ncu/profile.sh" "$MODE" "$OUT" gemm_device -- \
  "$HERE/build/gemm_bench" 8192 8192 8192 N T
