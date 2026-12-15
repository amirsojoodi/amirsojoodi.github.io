#!/usr/bin/env bash
# Compile-only reproduction of the experiments in the post (no GPU needed).
# Usage: ARCH=gfx1250 ROCM=/opt/rocm-7.14.0 bash build.sh [outdir]
set -euo pipefail
ROCM=${ROCM:-/opt/rocm-7.14.0}
ARCH=${ARCH:-gfx1250}
OUT=${1:-build}
HIPCC=$ROCM/bin/hipcc
LLVM=$ROCM/lib/llvm/bin
mkdir -p "$OUT"
cd "$(dirname "$0")"

# Single-TU experiments: assembly (-S) and resource usage (-Rpass-analysis)
for f in 0[1-9]_*.cpp 1[0-3]_*.cpp 14_single_tu.cpp 1[5-9]_*.cpp 20_*.cpp; do
  s=${f%.cpp}
  opt=-O2; [ "$s" = 11_opt_level_O0 ] && opt=-O0; [ "$s" = 12_opt_level_O3 ] && opt=-O3
  $HIPCC --offload-arch=$ARCH $opt -std=c++17 -S "$f" -o "$OUT/$s.s"
  $HIPCC --offload-arch=$ARCH -O2 -std=c++17 -c "$f" -o "$OUT/${s}_res.o" \
    -Rpass-analysis=kernel-resource-usage 2> "$OUT/$s.reslog" || true
done

# Experiment 21: device-side LLVM IR
$HIPCC --offload-arch=$ARCH -O2 -std=c++17 --cuda-device-only -emit-llvm -S \
  21_convergent_shuffle.cpp -o "$OUT/21_convergent_shuffle.ll"

# Experiment 14: cross-TU (-fgpu-rdc), unbundle + llvm-link + codegen
$HIPCC --offload-arch=$ARCH -fgpu-rdc -O2 -std=c++17 -c 14a_callee.cpp -o "$OUT/callee.o"
$HIPCC --offload-arch=$ARCH -fgpu-rdc -O2 -std=c++17 -c 14b_caller.cpp -o "$OUT/caller.o"
for t in callee caller; do
  $LLVM/clang-offload-bundler -unbundle -type=o -input="$OUT/$t.o" \
    -targets=hip-amdgcn-amd-amdhsa--$ARCH -output="$OUT/$t.bc"
done
$LLVM/llvm-link "$OUT/callee.bc" "$OUT/caller.bc" -o "$OUT/merged.bc"
$LLVM/clang++ -target amdgcn-amd-amdhsa -mcpu=$ARCH -O2 -x ir -S "$OUT/merged.bc" -o "$OUT/14_rdc.final.s"
echo "done: see $OUT/"
