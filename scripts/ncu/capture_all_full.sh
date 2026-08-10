#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
source "$ROOT/scripts/common.sh"

TRACK=${1:-all}
case "$TRACK" in
  all|fp32|bf16) ;;
  *) die "usage: $0 [all|fp32|bf16]" ;;
esac

FP32_VERSIONS=(
  fp32/v01_naive
  fp32/v02_coalesced
  fp32/v03_smem_tiled
  fp32/v04_register_1d
  fp32/v05_register_2d
  fp32/v06_double_buffer
)
BF16_VERSIONS=(
  bf16/v01_naive
  bf16/v02_smem_tiled
  bf16/v03_mma_sync
  bf16/v04_wgmma
  bf16/v05_tma
  bf16/v06_pipeline4
  bf16/v07_warp_specialized
  bf16/v08_scheduler_tuned
)

case "$TRACK" in
  fp32) VERSIONS=("${FP32_VERSIONS[@]}") ;;
  bf16) VERSIONS=("${BF16_VERSIONS[@]}") ;;
  all) VERSIONS=("${FP32_VERSIONS[@]}" "${BF16_VERSIONS[@]}") ;;
esac

require_command cmake
require_command ncu
require_command flock

LOG_DIR="$ROOT/logs/ncu"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/capture-all-full-${TRACK}-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[$(timestamp)] start track=$TRACK versions=${#VERSIONS[@]}"
echo "log=$LOG_FILE"

# -lineinfo 是源码行映射的前提。公共 profile.sh 还必须使用 --import-source yes，
# 才能让复制到其他机器的 .ncu-rep 独立显示远程 CUDA 源码。
grep -q -- '--import-source yes' "$ROOT/scripts/ncu/profile.sh" || \
  die "scripts/ncu/profile.sh is missing --import-source yes"

for version in "${VERSIONS[@]}"; do
  cmake_file="$ROOT/$version/CMakeLists.txt"
  [[ -f "$cmake_file" ]] || die "missing $cmake_file"
  grep -q -- '-lineinfo' "$cmake_file" || die "$version is missing CUDA -lineinfo"
done

for version in "${VERSIONS[@]}"; do
  echo
  echo "[$(timestamp)] build $version"
  "$ROOT/$version/build.sh"

  echo "[$(timestamp)] profile full $version"
  "$ROOT/$version/profile.sh" full
done

"$ROOT/scripts/ncu/verify_full_reports.sh" "$TRACK"
echo "[$(timestamp)] all source-enabled full reports complete"
