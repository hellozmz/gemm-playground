#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODE=${1:-basic}
OUT="$ROOT/results/ncu/bf16/v07_warp_specialized/8192x8192x8192/$MODE"
exec "$ROOT/scripts/ncu/profile.sh" "$MODE" "$OUT" 'cutlass::Kernel' -- \
  "$HERE/build/gemm_bench" --m=8192 --n=8192 --k=8192 --iterations=20 --raster=H --swizzle=1
