#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
VERSION=v4.3.0
EXPECTED=ecf6efa69e322477c2252d0e15db8b3e4244c17124b6320feb4a072b76fb1a1d
DEST="$PROJECT_ROOT/third_party/cutlass"
CACHE="${TMPDIR:-/tmp}/h200-gemm-cutlass-${VERSION}.tar.gz"
if [[ -f "$DEST/include/cute/tensor.hpp" ]]; then
  echo "CUTLASS $VERSION already installed at $DEST"
  exit 0
fi
require_command curl
require_command sha256sum
curl -L --fail --retry 3 "https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/$VERSION" -o "$CACHE"
ACTUAL=$(sha256sum "$CACHE" | awk '{print $1}')
[[ $ACTUAL == "$EXPECTED" ]] || die "CUTLASS checksum mismatch: $ACTUAL"
mkdir -p "$PROJECT_ROOT/third_party"
rm -rf "$DEST"
tar -xzf "$CACHE" -C "$PROJECT_ROOT/third_party"
mv "$PROJECT_ROOT/third_party/cutlass-${VERSION#v}" "$DEST"
test -f "$DEST/include/cute/tensor.hpp" || die "CUTLASS extraction incomplete"
echo "Installed CUTLASS $VERSION ($ACTUAL)"
