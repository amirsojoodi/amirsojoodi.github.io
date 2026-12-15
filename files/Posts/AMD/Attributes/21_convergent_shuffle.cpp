// Experiment 21 — The `convergent` attribute is orthogonal to uniformity
//
// What this tests:
//   Whether Clang marks a `__device__` function `convergent` in the emitted
//   LLVM IR, and whether that marking tracks the SAME thing as the
//   uniformity story in experiments 15-20 (it does not — see below).
//
//   `plain_ni` does only scalar arithmetic on its arguments: no cross-lane
//   operation appears anywhere in it. `shuffle_ni` calls `__shfl`, a genuine
//   cross-lane primitive whose result depends on which lanes execute it
//   together. `kernel_conv` calls both.
//
// Build (device-side LLVM IR, before the AMDGPU backend runs):
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 \
//         --cuda-device-only -emit-llvm -S 21_convergent_shuffle.cpp \
//         -o build/21_convergent_shuffle.ll
//
// Inspect:
//   grep -n "^define\|attributes #" build/21_convergent_shuffle.ll
//
// Verified result (ROCm 7.14.0 / gfx1250):
//   plain_ni    -> attributes DO NOT include `convergent`
//   shuffle_ni  -> attributes DO   include `convergent`
//   kernel_conv -> attributes DO   include `convergent` (propagated: it calls
//                  a convergent function, so it becomes convergent too)
//
// Conclusion: `convergent` is assigned per-function based on whether that
// function (or any function it calls, transitively) contains a cross-lane
// primitive (shuffle, ballot, reduce, barrier, ...). It has nothing to do
// with whether a function's ARGUMENTS are uniform or divergent, and nothing
// to do with `inline`/`noinline`/`always_inline`/`flatten` — those attributes
// control code placement (inlined vs. called); `convergent` controls code
// MOTION legality (the optimizer must not hoist, sink, speculate, or
// duplicate a convergent call across control flow in a way that changes
// which set of lanes execute it together, since that could change the
// result of the cross-lane op or, for a barrier, deadlock).
//
// This is why `convergent` does not belong in the same bucket as the
// SGPR/VGPR uniformity findings in experiments 15-20: it is a correctness
// attribute for a different, narrower class of operations (explicit
// cross-lane primitives), not a performance attribute for ordinary scalar
// arguments and branches.

#include <hip/hip_runtime.h>

__device__ __attribute__((noinline))
int plain_ni(int a, int b) { return a * b + 1; }

__device__ __attribute__((noinline))
int shuffle_ni(int v) { return __shfl(v, 0); }

__global__ void kernel_conv(int* out, int a, int b) {
    int r1 = plain_ni(a, b);
    int r2 = shuffle_ni(r1);
    out[threadIdx.x] = r2;
}
