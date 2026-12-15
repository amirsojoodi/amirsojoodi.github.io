// Experiment 13 — __attribute__((flatten)) on a __device__ function (multi-level hierarchy)
//
// What this tests:
//   __attribute__((flatten)) is placed on a __device__ function (level1), NOT on
//   the __global__ kernel. Level1 calls level2 (no attr), which calls level3 (noinline).
//
//   Call chain:
//     kernel_flatten_device   (no attribute)
//       └─ level1             __attribute__((flatten, noinline))
//              └─ level2      (no attribute)
//                     └─ level3  __attribute__((noinline))
//
//   The `flatten` on level1 mandates that its DIRECT callees (level2) are inlined
//   into level1's body. It does NOT transitively propagate through level2 into level3.
//   After level2 is inlined into level1, the call to level3 that came in with level2's
//   body is governed only by level3's own `noinline` attribute — which wins.
//
//   The `noinline` on level1 itself keeps it as a separate `.type @function` symbol in
//   the .s file, so we can inspect level1's body directly. Without noinline, level1
//   would be inlined into the kernel and the effect would only be visible there.
//
//   Each level uses a distinct scalar FP operation so the three bodies are
//   distinguishable in the disassembly:
//     level3: simple reduction sum of float4 (v_add_f32_e32)
//     level2: scales result by 2.0f          (v_mul_f32_e32 or v_add_f32)
//     level1: scales result by 0.5f          (v_mul_f32_e32)
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 13_flatten_device.cpp \
//         -o build/13_flatten_device.s
//
// Expected assembly:
//   grep -E "s_swap_pc_i64|s_set_pc_i64|@function" build/13_flatten_device.s
//
// Observed:
//   _Z6level315HIP_vector_typeIfLj4EE,@function  ← level3 emitted (noinline)
//   s_set_pc_i64 s[30:31]                        ← level3 return
//   _Z6level115HIP_vector_typeIfLj4EE,@function  ← level1 emitted (noinline)
//   s_swap_pc_i64 s[30:31], s[0:1]               ← level1 calls level3 (noinline wins)
//   s_set_pc_i64 s[30:31]                        ← level1 return
//   s_swap_pc_i64 s[30:31], s[0:1]               ← kernel calls level1 (noinline)
//
//   NO @function for level2 — inlined into level1 by flatten.
//
// Key conclusion: flatten on a __device__ function forces inlining of its DIRECT
// callees into its own body. It does NOT recursively flatten further levels of the
// call hierarchy. A noinline attribute on a deeper callee (level3) is not overridden
// by flatten on a shallower function (level1).

#include <hip/hip_runtime.h>

// level3: leaf function, noinline — will be called, not inlined
__device__ __attribute__((noinline))
float level3(float4 a) {
    // Simple sum reduction — produces v_add_f32_e32 instructions
    return a.x + a.y + a.z + a.w;
}

// level2: no attribute — will be inlined into level1 by flatten
// Multiplies level3's result by 2.0 to make it distinguishable in assembly
__device__
float level2(float4 a) {
    return level3(a) * 2.0f;
}

// level1: flatten + noinline
//   flatten: inlines level2 into level1's body
//   noinline: keeps level1 as a visible .type @function symbol
__device__ __attribute__((flatten, noinline))
float level1(float4 a) {
    return level2(a) * 0.5f;
}

__global__ void kernel_flatten_device(const float4* __restrict__ A,
                                       float* __restrict__ C,
                                       int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        C[i] = level1(A[i]);
}
