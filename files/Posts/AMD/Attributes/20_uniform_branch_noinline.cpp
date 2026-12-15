// Experiment 20 — Uniform branch condition, noinline
//
// What this tests:
//   Identical source to experiment 19, but `pure_uniform_ni` is `noinline`.
//   `a`, `b`, and therefore `r` are exactly as uniform as in experiment 19 —
//   nothing in the program's actual data ever diverges across lanes. This
//   isolates what a real call boundary costs a branch that is uniform by
//   construction but whose uniformity proof cannot cross the call.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 20_uniform_branch_noinline.cpp -o build/20_uniform_branch_noinline.s
//
// Expected assembly: the callee computes the multiply on VGPR operands
// (`v_mad_u32 v0, v1, v0, 1`) because its formal parameters arrived in VGPRs
// (see experiments 15/16, 17/18). The caller then cannot recover the fact
// that v0 (the return value) is uniform, so `if (r > 0)` is compiled as a
// fully general divergent branch even though every lane will agree:
//   s_mov_b32 s2, exec_lo              ← save EXEC (unnecessary here, but
//                                         required in the general case)
//   v_cmpx_lt_i32_e32 0, v0            ← per-lane vector compare + mask update
//   s_cbranch_execz .LBB1_2            ← branch only if EVERY lane masked off
// This is strictly more expensive than experiment 19's plain `s_cbranch_scc1`
// — one extra SALU instruction to stash EXEC, and the branch condition now
// occupies a VALU issue slot and a VCC-class comparison instead of a free
// SALU compare. Static VGPR/SGPR counts from `-Rpass-analysis=kernel-resource-
// usage` do not show this: NumVgprs is 2 in both experiment 19 and this one —
// the cost here is in instruction class (SALU vs VALU, scalar branch vs
// EXEC-mask branch), which only shows up by reading the disassembly.

#include <hip/hip_runtime.h>

__device__ __attribute__((noinline))
int pure_uniform_ni(int a, int b) { return a * b + 1; }

__global__ void kernel_pure_ni(int* __restrict__ out, int a, int b) {
    int r = pure_uniform_ni(a, b);
    if (r > 0) {
        out[threadIdx.x] = r;
    }
}
