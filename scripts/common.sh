#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PROJECT_ROOT
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
GPU_LOCK=${GPU_LOCK:-/tmp/h200-gemm-gpu0.lock}
export GPU_LOCK

timestamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
die() { echo "ERROR: $*" >&2; exit 1; }
require_command() { command -v "$1" >/dev/null || die "missing command: $1"; }

