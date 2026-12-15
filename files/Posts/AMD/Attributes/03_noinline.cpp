// Experiment 03 — __attribute__((noinline)), 1 caller kernel
//
// What this tests:
//   Forces the compiler to emit the device function as a separate callable
//   symbol and insert a real function call from the kernel. On AMD GPUs a
//   device-side function call uses s_swappc_b64 (swap program counter).
//
//   A noinline device function has its own SGPR/VGPR allocation, separate
//   from the kernel. The kernel must save/restore any live registers that
//   the callee clobbers — this can increase register pressure and reduce
//   occupancy compared to the inlined version.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 03_noinline.cpp -o build/03_noinline.s
//
// Expected assembly:
//   grep -E "s_swap_pc_i64|s_set_pc_i64|@function" build/03_noinline.s
//
// You will see:
//   .type _Z14device_dot4_ni...,@function   (the callee emitted as a symbol)
//   s_set_pc_i64 s[30:31]                   (return from the device function)
//   s_swap_pc_i64 s[30:31], s[0:1]          (call from the kernel)
//
// Arithmetic inside the callee body uses v_fmac_f32_e32 (fused multiply-add),
// because the noinline function is compiled independently with full FP opts.
// The inlined baseline (01) uses v_pk_mul_f32 + v_add_f32 instead, because
// the optimizer sees the full context and chooses packed SIMD operations.

#include <hip/hip_runtime.h>

__device__ __attribute__((noinline))
float device_dot4_ni(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__global__ void kernel_noinline(const float4* __restrict__ A,
                                 const float4* __restrict__ B,
                                 float* __restrict__ C,
                                 int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = device_dot4_ni(A[i], B[i]);
}
