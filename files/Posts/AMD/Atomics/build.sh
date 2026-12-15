#!/usr/bin/env bash
# Cross-compile every experiment to assembly for one target (no GPU needed).
# Usage: ./build.sh gfx950 [outdir]   or   ./build.sh gfx1250 [outdir]
set -euo pipefail
ARCH=${1:-gfx950}
OUT=${2:-build-$ARCH}
HIPCC=${HIPCC:-/opt/rocm-7.14.0/bin/hipcc}
SRC=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
for f in "$SRC"/0[1-6]_*.cpp; do
  stem=$(basename "$f" .cpp)
  "$HIPCC" --offload-arch="$ARCH" -O2 -std=c++17 -S "$f" -o "$OUT/$stem.s"
done
# Group kernels with byte-identical generated code:
#   python3 summarize_asm.py "$OUT"/*.s
# Render source + assembly per group for one file:
#   python3 render_groups.py 03_atomic_fetch_add.cpp "$OUT"/03_atomic_fetch_add.s
