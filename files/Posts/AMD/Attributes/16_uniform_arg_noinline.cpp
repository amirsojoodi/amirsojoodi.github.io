// Experiment 16 — Uniform argument, noinline
//
// What this tests:
//   Identical source to experiment 15, but `scale_ni` is `noinline`, so a
//   real s_swap_pc_i64 call happens. `u` is exactly as uniform at the call
//   site as it was in experiment 15 (it's the same kernel argument) — the
//   question is whether that uniformity survives the call boundary.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 16_uniform_arg_noinline.cpp -o build/16_uniform_arg_noinline.s
//
// Expected assembly: it does not survive. The AMDGPU non-kernel calling
// convention has no SGPR argument slot — every formal parameter is a VGPR.
// The kernel must broadcast `u` out of its SGPR before the call:
//   v_mov_b32_e32 v0, s2                  ← broadcast uniform u: SGPR -> VGPR
//   s_swap_pc_i64 s[30:31], s[0:1]
// Inside the callee, the same multiply that was `v_mul_lo_u32 v1, v1, s2`
// (one SGPR operand, free broadcast) in the inlined version becomes
//   v_mul_lo_u32 v1, v1, v0                ← now vector-vector, no SGPR left
// and the loop-bound compare becomes a per-lane vector compare instead of a
// scalar one (contrast with experiment 15's implicit scalar compare).
// TotalNumSgprs also jumps from 8 (experiment 15, all inlined) to 34 (this
// experiment: link register s[30:31] + frame pointer s32 + callee's own
// 32-SGPR frame), matching the SGPR-jump mechanism already documented for
// plain noinline calls — uniformity loss compounds the same cost, it does
// not add a new one.

#include <hip/hip_runtime.h>

__device__ __attribute__((noinline))
int scale_ni(int u, int lane_val) {
    int acc = 0;
    for (int j = 0; j < u; j++) acc += lane_val;
    return acc;
}

__global__ void kernel_uniform_ni(const int* __restrict__ in,
                                   int* __restrict__ out,
                                   int u) {
    int lane_val = in[threadIdx.x];
    out[threadIdx.x] = scale_ni(u, lane_val);
}
