#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODE=${1:-basic}
OUT="$ROOT/results/ncu/fp32/v05_register_2d/8192x8192x8192/$MODE"
exec "$ROOT/scripts/ncu/profile.sh" "$MODE" "$OUT" gemm_fp32_v05 -- \
  "$HERE/build/gemm_bench" --m 8192 --n 8192 --k 8192 --warmup 11 --iters 1 --no-reference
