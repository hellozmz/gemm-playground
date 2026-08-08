#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

for d in fp32/v01_naive fp32/v02_coalesced fp32/v03_smem_tiled \
         fp32/v04_register_1d fp32/v05_register_2d fp32/v06_double_buffer; do
  "$d/run.sh" --m 257 --n 263 --k 269 --warmup 1 --iters 2
done

for d in bf16/v01_naive bf16/v02_smem_tiled bf16/v03_mma_sync; do
  "$d/run.sh" --m 257 --n 263 --k 269 --warmup 1 --iters 2
done

for d in bf16/v04_wgmma bf16/v05_tma bf16/v06_pipeline4; do
  M=256 N=256 K=256 "$d/run.sh"
done

for d in bf16/v07_warp_specialized bf16/v08_scheduler_tuned; do
  M=256 N=256 K=256 ITERS=2 "$d/run.sh"
done

for backend in cublas cublaslt; do
  for dtype in fp32 bf16; do
    baselines/cublas/run.sh --backend "$backend" --dtype "$dtype" \
      --m 256 --n 256 --k 256 --warmup 1 --iters 2
  done
done

python3 - <<'PY'
import csv
from pathlib import Path
timings = list(csv.DictReader(open("results/timings.csv")))
ncu = list(csv.DictReader(open("results/ncu_summary.csv")))
assert len(timings) == 14 and all(r["correct"] == "true" for r in timings)
assert len(ncu) == 81
assert Path("reports/figures/h200-gemm-progress.png").stat().st_size > 100_000
assert Path("results/sweeps/bf16-v08-raster-swizzle.csv").read_text().count("\n") == 13
PY

echo DYNAMIC_ALL_VERSIONS_AUDIT_PASS
