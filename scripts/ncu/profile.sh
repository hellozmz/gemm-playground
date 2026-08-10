#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh"
require_command ncu
# MODE 决定采集成本：basic 快，roofline/stalls 面向假设验证，full 最慢。
# OUTPUT_BASE 同时生成 .ncu-rep、可复现命令和 raw CSV；KERNEL_REGEX 必须只命中目标 kernel。
[[ $# -ge 4 ]] || die "usage: $0 MODE OUTPUT_BASE KERNEL_REGEX -- command [args...]"
MODE=$1; OUTPUT=$2; KERNEL_REGEX=$3; shift 3
[[ $1 == -- ]] || die "missing -- before command"
shift
mkdir -p "$(dirname "$OUTPUT")"
case "$MODE" in
  basic) SECTIONS=(--set basic) ;;
  roofline) SECTIONS=(--section SpeedOfLight --section SpeedOfLight_RooflineChart --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis) ;;
  stalls) SECTIONS=(--section SchedulerStats --section WarpStateStats --section Occupancy --section LaunchStats --section SourceCounters) ;;
  full) SECTIONS=(--set full) ;;
  *) die "unknown NCU mode: $MODE" ;;
esac
# 只分析预热后的一个目标 launch。NCU replay 会显著扰动程序内部计时，因此 NCU 数值
# 只用于架构指标；最终 TFLOP/s 必须来自不挂 profiler 的独立运行。
NCU_CMD=(ncu
  --kernel-name "regex:${KERNEL_REGEX}"
  --launch-skip 10 --launch-count 1
  # -lineinfo 建立 SASS/PTX 到源码行的映射；--import-source 将远程源码嵌入
  # .ncu-rep，使报告复制到无 CUDA/GPU 的本地 Mac 后仍能显示 CUDA Source。
  --import-source yes
  "${SECTIONS[@]}"
  --export "$OUTPUT" --force-overwrite
  "$@")
# 逐参数写入 shell-escaped 命令，但不在行尾留下空格，保证记录可直接复制且通过 diff --check。
printf '%q' "${NCU_CMD[0]}" > "${OUTPUT}.command.txt"
printf ' %q' "${NCU_CMD[@]:1}" >> "${OUTPUT}.command.txt"
printf '\n' >> "${OUTPUT}.command.txt"
# flock 串行化 GPU profiling，避免多个版本并行采集导致报告相互污染。
flock "$GPU_LOCK" "${NCU_CMD[@]}"
# raw page 是 collect_results.py 的唯一输入，避免人工从 UI 抄数。
ncu --import "${OUTPUT}.ncu-rep" --csv --page raw > "${OUTPUT}.csv"
