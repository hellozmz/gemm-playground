#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT="$ROOT/results/sweeps/bf16-v08-raster-swizzle.csv"
mkdir -p "$(dirname "$OUT")"
echo "raster,swizzle,version,track,dtype,m,n,k,avg_ms,tflops,correct,max_abs,optimization" > "$OUT"
for raster in H M N; do
  for swizzle in 1 2 4 8; do
    line=$("$HERE/build/gemm_bench" --m=8192 --n=8192 --k=8192 --iterations=20 \
      --raster="$raster" --swizzle="$swizzle" | tail -1)
    printf '%s,%s,%s\n' "$raster" "$swizzle" "$line" | tee -a "$OUT"
  done
done
echo "wrote $OUT"
