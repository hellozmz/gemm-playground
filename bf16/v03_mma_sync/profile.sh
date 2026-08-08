#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODE=${1:-basic}
OUT="$ROOT/results/ncu/bf16/v03_mma_sync/8192x8192x8192/$MODE"
exec "$ROOT/scripts/ncu/profile.sh" "$MODE" "$OUT" gemm_bf16_v03 -- \
  "$HERE/build/gemm_bench" --m 8192 --n 8192 --k 8192 --warmup 11 --iters 1 --no-reference
