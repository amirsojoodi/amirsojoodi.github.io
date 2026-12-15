// Experiment 09 — __attribute__((noinline)), 5 caller kernels
//
// What this tests:
//   With noinline and 5 independent caller kernels, the compiler emits exactly
//   ONE .func definition of the device function and 5 separate s_swappc_b64
//   call instructions — one per kernel.
//
//   This is the code-size-efficient choice: the device function body appears
//   once in the binary. Each kernel pays the call overhead (saving/restoring
//   registers, s_swappc_b64 latency) but avoids duplicating the callee body.
//
//   Trade-off vs. experiment 08 (inlined baseline):
//   - Fewer instructions in the binary overall
//   - Higher per-call overhead (s_swappc_b64 + register save/restore)
//   - Callee register allocation is independent of each caller's
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 09_multi_caller_noinline.cpp -o build/09_multi_caller_noinline.s
//
// Expected assembly:
//   grep -c "s_swap_pc_i64" build/09_multi_caller_noinline.s  → 5 (one per kernel)
//   grep "@function" build/09_multi_caller_noinline.s | head -1  → device_dot4_ni_mc (the shared callee, first in file)
//   grep -c "amdhsa_kernel" build/09_multi_caller_noinline.s   → 5

#include <hip/hip_runtime.h>

__device__ __attribute__((noinline))
float device_dot4_ni_mc(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

#define MAKE_KERNEL(NAME)                                                       \
__global__ void NAME(const float4* __restrict__ A,                             \
                      const float4* __restrict__ B,                             \
                      float* __restrict__ C, int n) {                           \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                             \
    if (i < n) C[i] = device_dot4_ni_mc(A[i], B[i]);                          \
}

MAKE_KERNEL(kernel_ni_mc_a)
MAKE_KERNEL(kernel_ni_mc_b)
MAKE_KERNEL(kernel_ni_mc_c)
MAKE_KERNEL(kernel_ni_mc_d)
MAKE_KERNEL(kernel_ni_mc_e)
