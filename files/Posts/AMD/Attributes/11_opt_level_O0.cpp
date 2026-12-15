// Experiment 11 — Baseline at -O0, 1 caller kernel
//
// What this tests:
//   At -O0 the compiler disables most optimizations, including automatic
//   inlining. A plain __device__ function without any attribute is NOT inlined:
//   the compiler emits a .func symbol and inserts s_swappc_b64 in the kernel.
//
//   Compare with experiment 01 (-O2): same source, different optimization level,
//   different outcome. This demonstrates that inlining in the baseline case is
//   an optimizer decision, not a language guarantee.
//
//   Note: even __attribute__((always_inline)) at -O0 still inlines (the
//   attribute overrides the optimization level — it is a mandate, not a hint).
//   That behavior is NOT shown here; this experiment focuses on the baseline
//   default (no attribute) at -O0.
//
// Build (this experiment is built with -O0):
//   hipcc --offload-arch=gfx1250 -O0 -std=c++17 -S 11_opt_level_O0.cpp -o build/11_opt_level_O0.s
//
// Expected assembly:
//   grep -E "s_swap_pc_i64|s_set_pc_i64|@function" build/11_opt_level_O0.s
//
// At -O0: device_dot4_O0 appears as a separate @function symbol.
// The kernel calls it via s_swap_pc_i64.
// At -O0 the compiler also emits calls to ockl runtime helpers
// (__ockl_get_group_id, __ockl_get_local_size, __ockl_get_local_id) to
// implement blockIdx/blockDim/threadIdx — these appear as additional
// s_swap_pc_i64 instructions. The .s is ~8000 lines vs ~390 at -O2.
// Contrast: experiment 01 at -O2 shows no s_swap_pc_i64 for the same source.

#include <hip/hip_runtime.h>

__device__ float device_dot4_O0(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__global__ void kernel_O0(const float4* __restrict__ A,
                           const float4* __restrict__ B,
                           float* __restrict__ C,
                           int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = device_dot4_O0(A[i], B[i]);
}
