#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh"
require_command ncu
require_command nvidia-smi
echo "timestamp=$(timestamp)"
nvidia-smi --query-gpu=index,name,uuid,compute_cap --format=csv,noheader
ncu --version | head -4
ncu --query-metrics | head -5

