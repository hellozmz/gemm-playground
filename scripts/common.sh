#!/usr/bin/env bash
set -euo pipefail

# 所有脚本共用的环境合同：默认只使用 GPU 0，并用 flock 文件防止多个 NCU/benchmark
# 同时占用同一张卡。教学实验最怕“另一个进程抢 GPU”造成无法解释的性能波动。

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PROJECT_ROOT
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# 如果主动切换 CUDA_VISIBLE_DEVICES，请同时设置独立 GPU_LOCK，避免不同实验误用同一锁。
GPU_LOCK=${GPU_LOCK:-/tmp/h200-gemm-gpu0.lock}
export GPU_LOCK

timestamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
die() { echo "ERROR: $*" >&2; exit 1; }
require_command() { command -v "$1" >/dev/null || die "missing command: $1"; }
