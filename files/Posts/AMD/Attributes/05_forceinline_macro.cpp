// Experiment 05 — __forceinline__ (HIP macro), 1 caller kernel
//
// What this tests:
//   HIP defines __forceinline__ as __attribute__((always_inline)) __inline__.
//   This experiment verifies that __forceinline__ expands to the same behavior
//   as __attribute__((always_inline)) — i.e., the function is always inlined
//   and produces identical assembly to experiment 02.
//
//   __forceinline__ is the idiomatic HIP/CUDA spelling; __attribute__((always_inline))
//   is the underlying GCC/Clang attribute. Both compile to the same assembly.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 05_forceinline_macro.cpp -o build/05_forceinline_macro.s
//
// Expected assembly:
//   grep -E "s_swappc_b64|\.func " build/05_forceinline_macro.s
//
// No s_swappc_b64, no .func for device_dot4_fi — always inlined.
// Assembly should be structurally identical to experiment 02.

#include <hip/hip_runtime.h>

__device__ __forceinline__
float device_dot4_fi(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__global__ void kernel_forceinline(const float4* __restrict__ A,
                                    const float4* __restrict__ B,
                                    float* __restrict__ C,
                                    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = device_dot4_fi(A[i], B[i]);
}
