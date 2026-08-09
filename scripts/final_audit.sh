#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

# 第一组使用非对称、非 tile 整倍数 shape，专门暴露 M/N 颠倒、越界和边界补零错误。
for d in fp32/v01_naive fp32/v02_coalesced fp32/v03_smem_tiled \
         fp32/v04_register_1d fp32/v05_register_2d fp32/v06_double_buffer; do
  "$d/run.sh" --m 257 --n 263 --k 269 --warmup 1 --iters 2
done

for d in bf16/v01_naive bf16/v02_smem_tiled bf16/v03_mma_sync; do
  "$d/run.sh" --m 257 --n 263 --k 269 --warmup 1 --iters 2
done

# Hopper WGMMA/TMA 教学 kernel 当前合同要求 tile 对齐，因此用 256³ 验证受支持路径。
# “支持任意 shape”尚未实现，不能用测试脚本偷偷掩盖这一限制。
for d in bf16/v04_wgmma bf16/v05_tma bf16/v06_pipeline4; do
  M=256 N=256 K=256 "$d/run.sh"
done

# v07/v08 在 256³ 会真正运行 CUTLASS device reference；8192³ 性能运行不会重复 reference。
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
assert len(timings) == 14
# canonical CSV 必须诚实保留 mean/median 差异，并把未在本次大 shape 运行的验证写成 not_checked。
assert {r["timing_statistic"] for r in timings} <= {"mean", "median"}
assert all(r["validation"] in {"true", "not_checked"} for r in timings)
assert sum(r["validation"] == "not_checked" for r in timings) == 5
assert len(ncu) == 81
assert Path("reports/figures/h200-gemm-progress.png").stat().st_size > 100_000
assert Path("results/sweeps/bf16-v08-raster-swizzle.csv").read_text().count("\n") == 13
PY

echo DYNAMIC_ALL_VERSIONS_AUDIT_PASS
