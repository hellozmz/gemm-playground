#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
M=${M:-8192}; N=${N:-8192}; K=${K:-8192}; ITERS=${ITERS:-20}
exec "$HERE/build/gemm_bench" --m="$M" --n="$N" --k="$K" --iterations="$ITERS" --raster=H --swizzle=1
