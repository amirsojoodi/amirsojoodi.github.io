// Experiment 06 — __attribute__((noinline, used)), 1 caller kernel
//
// What this tests:
//   noinline: prevents inlining, emits the function as a separate .func symbol.
//   used: marks the symbol as referenced so the device-side dead-code eliminator
//         (DCE / linker GC) does not remove it even if it appears unreferenced
//         from the compiler's perspective.
//
//   For a __device__ function that IS called by a kernel, `used` adds nothing
//   visible — the symbol is already reachable. The interesting case is when
//   the function is NOT called (see experiment 07 for the always_inline variant).
//   Here we confirm that noinline + used on a called function still produces
//   the expected call instruction.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 06_noinline_used.cpp -o build/06_noinline_used.s
//
// Expected assembly:
//   grep -E "s_swappc_b64|s_setpc_b64|\.func " build/06_noinline_used.s
//
// Same as experiment 03: .func symbol present, s_setpc_b64 in callee,
// s_swappc_b64 in kernel. `used` does not change call semantics.

#include <hip/hip_runtime.h>

__device__ __attribute__((noinline, used))
float device_dot4_ni_used(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__global__ void kernel_noinline_used(const float4* __restrict__ A,
                                      const float4* __restrict__ B,
                                      float* __restrict__ C,
                                      int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = device_dot4_ni_used(A[i], B[i]);
}
