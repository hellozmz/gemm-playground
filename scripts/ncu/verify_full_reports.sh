#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
source "$ROOT/scripts/common.sh"

TRACK=${1:-all}
case "$TRACK" in
  all) ROOTS=(fp32 bf16); EXPECTED=14 ;;
  fp32) ROOTS=(fp32); EXPECTED=6 ;;
  bf16) ROOTS=(bf16); EXPECTED=8 ;;
  *) die "usage: $0 [all|fp32|bf16]" ;;
esac

count=0
for track in "${ROOTS[@]}"; do
  for version_dir in "$ROOT/$track"/v*; do
    version=$(basename "$version_dir")
    result_dir="$ROOT/results/ncu/$track/$version/8192x8192x8192"
    report="$result_dir/full.ncu-rep"
    command_file="$result_dir/full.command.txt"
    csv="$result_dir/full.csv"

    [[ -s "$report" ]] || die "missing or empty report: $report"
    [[ -s "$command_file" ]] || die "missing command record: $command_file"
    [[ -s "$csv" ]] || die "missing raw CSV: $csv"
    grep -q -- '--import-source yes' "$command_file" || \
      die "report was not captured with --import-source yes: $command_file"
    grep -q -- '--set full' "$command_file" || \
      die "report was not captured with --set full: $command_file"
    count=$((count + 1))
    printf 'OK  %-5s %-24s %10s bytes\n' "$track" "$version" "$(wc -c < "$report" | tr -d ' ')"
  done
done

[[ $count -eq $EXPECTED ]] || die "expected $EXPECTED reports, verified $count"
echo "verified $count source-enabled full reports"
