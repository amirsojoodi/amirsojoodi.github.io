// Experiment 08 — plain __device__, 5 caller kernels
//
// What this tests:
//   With 5 independent kernels all calling the same plain __device__ function,
//   the compiler must decide per call-site whether to inline. At -O2 on
//   gfx1250, the AMDGPU backend inlines small functions eagerly — so the
//   result is 5 independent inlined copies, one per kernel.
//
//   This produces code-size bloat (the body is duplicated 5 times) but
//   eliminates all call overhead. Each kernel has its own independent register
//   allocation, unaffected by the others.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 08_multi_caller_baseline.cpp -o build/08_multi_caller_baseline.s
//
// Expected assembly:
//   grep -c "s_swappc_b64" build/08_multi_caller_baseline.s  → 0 (all inlined)
//   grep -c "amdhsa_kernel" build/08_multi_caller_baseline.s → 5 (5 kernel metadata blocks)
//
// There is no shared .func for device_dot4_mc: each kernel gets its own copy.

#include <hip/hip_runtime.h>

__device__ float device_dot4_mc(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

#define MAKE_KERNEL(NAME)                                                       \
__global__ void NAME(const float4* __restrict__ A,                             \
                      const float4* __restrict__ B,                             \
                      float* __restrict__ C, int n) {                           \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                             \
    if (i < n) C[i] = device_dot4_mc(A[i], B[i]);                              \
}

MAKE_KERNEL(kernel_mc_a)
MAKE_KERNEL(kernel_mc_b)
MAKE_KERNEL(kernel_mc_c)
MAKE_KERNEL(kernel_mc_d)
MAKE_KERNEL(kernel_mc_e)
