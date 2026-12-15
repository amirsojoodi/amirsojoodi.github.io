// Experiment 15 — Uniform argument, always_inline
//
// What this tests:
//   `u` is a plain kernel argument — every lane in the wave holds the same
//   value, so it is "uniform"/"convergent-value" (not to be confused with the
//   `convergent` function attribute). `lane_val` is per-lane data loaded from
//   global memory — divergent. The loop is a textbook LLVM strength-reduction
//   target (acc += lane_val, u times == lane_val * u), so at -O2 it collapses
//   to a single multiply even before inlining is considered — this experiment
//   shows what register class that multiply's uniform operand ends up in.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 15_uniform_arg_inlined.cpp -o build/15_uniform_arg_inlined.s
//
// Expected assembly: `u` never leaves the scalar file. It is loaded with
// s_load_b32 into an SGPR and consumed directly as the scalar operand of a
// VALU op: `v_mul_lo_u32 v1, v1, s2` — one VALU instruction, zero VGPRs spent
// materializing `u`, because AMDGPU VALU instructions accept one SGPR source
// operand that the hardware broadcasts to every lane for free.

#include <hip/hip_runtime.h>

__device__ __attribute__((always_inline))
int scale_ai(int u, int lane_val) {
    int acc = 0;
    for (int j = 0; j < u; j++) acc += lane_val;
    return acc;
}

__global__ void kernel_uniform_ai(const int* __restrict__ in,
                                   int* __restrict__ out,
                                   int u) {
    int lane_val = in[threadIdx.x];
    out[threadIdx.x] = scale_ai(u, lane_val);
}
