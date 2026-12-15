// Experiment 02 — __attribute__((always_inline)), 1 caller kernel
//
// What this tests:
//   Forces the compiler to inline the device function regardless of its
//   inlining heuristic. On gfx1250 at -O2 this is the same as the baseline
//   because the compiler already inlines by default — but the attribute makes
//   the behavior guaranteed even if the function were larger.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 02_always_inline.cpp -o build/02_always_inline.s
//
// Expected assembly:
//   grep -E "s_swappc_b64|\.func " build/02_always_inline.s
//
// No s_swappc_b64, no .func for device_dot4_ai — always inlined.
// The function symbol does NOT appear in the .s because always_inline with a
// single caller allows the compiler to omit the out-of-line copy entirely.

#include <hip/hip_runtime.h>

__device__ __attribute__((always_inline))
float device_dot4_ai(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__global__ void kernel_always_inline(const float4* __restrict__ A,
                                      const float4* __restrict__ B,
                                      float* __restrict__ C,
                                      int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = device_dot4_ai(A[i], B[i]);
}
