// Experiment 12 — Baseline at -O3, 1 caller kernel
//
// What this tests:
//   At -O3 the compiler applies all optimizations including more aggressive
//   inlining, loop unrolling, and vectorization. A plain __device__ function
//   is inlined at -O3 (same as -O2 for this size), but the generated arithmetic
//   may differ: the compiler may fuse multiply-adds into v_fmac_f32 or
//   v_fma_f32 instructions, and may reorder operations for better ILP.
//
//   Resource usage: -O3 may produce tighter code (fewer VGPRs via better
//   register reuse) or more VGPRs (if the optimizer unrolls loops or creates
//   more temporaries). The .reslog for this experiment uses DEFAULT_OPT (-O2)
//   for fair comparison with other experiments.
//
// Build (this experiment is built with -O3):
//   hipcc --offload-arch=gfx1250 -O3 -std=c++17 -S 12_opt_level_O3.cpp -o build/12_opt_level_O3.s
//
// Expected assembly:
//   grep -E "s_swappc_b64|v_fma_f32|v_fmac_f32" build/12_opt_level_O3.s
//
// No s_swappc_b64 (inlined, same as -O2).
// v_fma_f32 or v_fmac_f32 may appear (fused multiply-add, absent at -O2 which uses v_mul_f32 + v_add_f32).

#include <hip/hip_runtime.h>

__device__ float device_dot4_O3(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__global__ void kernel_O3(const float4* __restrict__ A,
                           const float4* __restrict__ B,
                           float* __restrict__ C,
                           int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = device_dot4_O3(A[i], B[i]);
}
