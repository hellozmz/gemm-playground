#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh"
require_command ncu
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
printf '%q ' "$@" > "${OUTPUT}.command.txt"; printf '\n' >> "${OUTPUT}.command.txt"
flock "$GPU_LOCK" ncu \
  --kernel-name "regex:${KERNEL_REGEX}" \
  --launch-skip 10 --launch-count 1 \
  "${SECTIONS[@]}" \
  --export "$OUTPUT" --force-overwrite \
  "$@"
ncu --import "${OUTPUT}.ncu-rep" --csv --page raw > "${OUTPUT}.csv"

