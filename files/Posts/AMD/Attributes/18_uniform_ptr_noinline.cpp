// Experiment 18 — Uniform pointer + uniform index, noinline
//
// What this tests:
//   Identical source to experiment 17, but `read_uniform_ni` is `noinline`.
//   `table` and `idx` are exactly as uniform at the call site as in
//   experiment 17 — this isolates the cost of the call boundary itself on a
//   memory read, the most consequential case in practice (scalar-cache reads
//   are dramatically cheaper than per-lane vector reads of the same address).
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 18_uniform_ptr_noinline.cpp -o build/18_uniform_ptr_noinline.s
//
// Expected assembly: the caller must materialize both arguments into VGPRs
// before the call (the AMDGPU non-kernel ABI has no SGPR argument slot):
//   v_dual_mov_b32 v0, s4 :: v_dual_mov_b32 v1, s5   ← broadcast pointer (2 VGPRs)
//   v_mov_b32_e32 v2, s2                             ← broadcast idx
//   s_swap_pc_i64 s[30:31], s[0:1]
// Inside the callee, the address arithmetic that was free scalar math in
// experiment 17 is now real VALU work, and the load itself changes class:
//   v_ashrrev_i32_e32 v3, 31, v2
//   v_lshl_add_u64 v[0:1], v[2:3], 2, v[0:1]
//   flat_load_b32 v0, v[0:1]           ← per-lane vector load, not s_load
// Every lane in the wave issues this load for the identical address; the L1
// may coalesce it, but the access no longer uses the dedicated scalar-cache
// path and instead consumes vector-memory issue/VGPR budget for data that is
// bitwise identical across the whole wave.

#include <hip/hip_runtime.h>

__device__ __attribute__((noinline))
int read_uniform_ni(const int* __restrict__ table, int idx) {
    return table[idx];
}

__global__ void kernel_ptr_ni(const int* __restrict__ table,
                               int* __restrict__ out,
                               int idx) {
    int v = read_uniform_ni(table, idx);
    out[threadIdx.x] = v;
}
