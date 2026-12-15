// Experiment 07 — __attribute__((always_inline, used)), 1 caller kernel
//
// What this tests:
//   always_inline + used is a paradoxical combination:
//   - always_inline: the compiler must inline every call site; it may (and
//     usually does) suppress the out-of-line definition entirely.
//   - used: the device-side dead-code eliminator must NOT remove the symbol.
//
//   The question is: does `used` force the symbol to be emitted even when
//   always_inline would normally eliminate the out-of-line copy?
//
//   On gfx1250 (clang/AMDGPU backend), `used` wins: the function is still
//   emitted as a .func symbol in the .s even though no call sites reference it
//   (all calls were inlined). This is the device-side analogue of the host
//   behavior where `__attribute__((used))` prevents the optimizer from removing
//   an apparently-unreferenced function.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 07_always_inline_used.cpp -o build/07_always_inline_used.s
//
// Expected assembly:
//   grep -E "s_swap_pc_i64|s_set_pc_i64|@function" build/07_always_inline_used.s
//
// No s_swap_pc_i64 in the kernel (call was inlined).
// _Z19device_dot4_ai_used... @function IS present (used keeps the symbol).
// s_set_pc_i64 s[30:31] present inside that out-of-line body (its return).

#include <hip/hip_runtime.h>

__device__ __attribute__((always_inline, used))
float device_dot4_ai_used(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__global__ void kernel_always_inline_used(const float4* __restrict__ A,
                                           const float4* __restrict__ B,
                                           float* __restrict__ C,
                                           int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = device_dot4_ai_used(A[i], B[i]);
}
