// Experiment 14 — Control: single-TU (callee + caller in the same file)
//
// What this tests:
//   This is the single-TU control for the cross-TU experiment. The device helper
//   and the kernel that calls it are in the same translation unit. At -O2 the
//   compiler applies its normal inlining heuristic: a small float4 dot-product
//   is inlined (same as experiment 01).
//
//   Compare this with the RDC experiments (14_rdc_*), where the callee lives in
//   a separate TU. The question: does the cross-TU link-time optimizer (RDC mode)
//   produce the same inlining decision as same-TU compilation?
//
// Build (non-RDC, no -fgpu-rdc flag needed):
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 14_single_tu.cpp \
//         -o build/14_single_tu.s
//
// Expected assembly:
//   grep -E "s_swap_pc_i64|@function" build/14_single_tu.s
//
// At -O2 the helper is inlined (same as experiment 01):
//   - Only kernel_single_tu has a @function label; device_dot4_singletu does not.
//   - No s_swap_pc_i64.

#include <hip/hip_runtime.h>

__device__ float device_dot4_singletu(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__global__ void kernel_single_tu(const float4* __restrict__ A,
                                  const float4* __restrict__ B,
                                  float* __restrict__ C,
                                  int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = device_dot4_singletu(A[i], B[i]);
}
