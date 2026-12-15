// Experiment 01 — Baseline: plain __device__, no attribute, 1 caller kernel
//
// What this tests:
//   The compiler's default inlining decision at -O2 for a plain __device__
//   function. On AMD/gfx1250, the default heuristic inlines small functions.
//   A float4 dot-product (8 multiplies + 3 adds) is large enough to exercise
//   the heuristic but small enough that the compiler typically inlines it.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 01_baseline.cpp -o build/01_baseline.s
//
// Expected assembly (check with):
//   grep -E "s_swappc_b64|\.func " build/01_baseline.s
//
// At -O2 the compiler inlines the helper: no s_swappc_b64, no .func for
// device_dot4. The kernel body contains the inlined arithmetic directly.

#include <hip/hip_runtime.h>

__device__ float device_dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__global__ void kernel_baseline(const float4* __restrict__ A,
                                 const float4* __restrict__ B,
                                 float* __restrict__ C,
                                 int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = device_dot4(A[i], B[i]);
}
