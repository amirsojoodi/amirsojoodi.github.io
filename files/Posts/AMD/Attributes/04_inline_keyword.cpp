// Experiment 04 — C++ `inline` keyword on __device__, 1 caller kernel
//
// What this tests:
//   The C++ `inline` keyword is a linkage specifier, not an inlining mandate.
//   It tells the linker that multiple definitions of this function are allowed
//   (ODR-exempt), but it does NOT force the compiler to inline the body.
//   At -O2 the compiler still makes its own heuristic decision.
//
//   For __device__ functions in HIP, `inline` has the same effect as on the
//   host: the function may or may not be inlined. The compiler treats it as a
//   hint at best.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 04_inline_keyword.cpp -o build/04_inline_keyword.s
//
// Expected assembly:
//   grep -E "s_swappc_b64|\.func " build/04_inline_keyword.s
//
// At -O2: typically inlined (same behavior as baseline), because the compiler's
// heuristic already inlines this size. No s_swappc_b64.
// Contrast with __forceinline__: the C++ `inline` keyword gives the compiler
// freedom to ignore the hint.

#include <hip/hip_runtime.h>

inline __device__ float device_dot4_ik(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__global__ void kernel_inline_keyword(const float4* __restrict__ A,
                                       const float4* __restrict__ B,
                                       float* __restrict__ C,
                                       int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = device_dot4_ik(A[i], B[i]);
}
