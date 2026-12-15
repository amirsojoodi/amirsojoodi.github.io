// Experiment 10 — __attribute__((always_inline)), 5 caller kernels
//
// What this tests:
//   always_inline with 5 callers: the compiler MUST inline at every call site.
//   Result: 5 independent inlined copies, identical to the baseline (experiment 08)
//   but now guaranteed — even if the function grew larger.
//
//   Because always_inline mandates inlining at every call site and there are no
//   remaining callers, the compiler is free to omit the out-of-line .func
//   definition entirely (contrast with experiment 07 where `used` prevented this).
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 10_multi_caller_always_inline.cpp -o build/10_multi_caller_always_inline.s
//
// Expected assembly:
//   grep -c "s_swappc_b64" build/10_multi_caller_always_inline.s  → 0 (all inlined)
//   grep "\.func " build/10_multi_caller_always_inline.s            → (no .func for device_dot4_ai_mc)
//   grep -c "amdhsa_kernel" build/10_multi_caller_always_inline.s  → 5

#include <hip/hip_runtime.h>

__device__ __attribute__((always_inline))
float device_dot4_ai_mc(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

#define MAKE_KERNEL(NAME)                                                       \
__global__ void NAME(const float4* __restrict__ A,                             \
                      const float4* __restrict__ B,                             \
                      float* __restrict__ C, int n) {                           \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                             \
    if (i < n) C[i] = device_dot4_ai_mc(A[i], B[i]);                          \
}

MAKE_KERNEL(kernel_ai_mc_a)
MAKE_KERNEL(kernel_ai_mc_b)
MAKE_KERNEL(kernel_ai_mc_c)
MAKE_KERNEL(kernel_ai_mc_d)
MAKE_KERNEL(kernel_ai_mc_e)
