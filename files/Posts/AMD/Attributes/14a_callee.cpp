// Experiment 14 — Cross-TU callee definitions
//
// This file defines ONLY __device__ functions; it contains no __global__ kernels.
// It must be compiled with -fgpu-rdc and linked with 14b_caller.cpp.
//
// Five callee variants with different attributes:
//   device_dot4_plain      — no attribute (compiler decides at link-time IPO)
//   device_dot4_noinline   — __attribute__((noinline)): always a real call cross-TU
//   device_dot4_ai         — __attribute__((always_inline)): inlined at link time
//   device_dot4_fi         — __forceinline__: expands to always_inline
//   device_dot4_used_ni    — __attribute__((noinline, used)): noinline + kept alive
//
// The `used` on device_dot4_used_ni means the device-side dead-code eliminator
// must NOT remove the symbol, even if no kernel in 14b_caller.cpp calls it.
// The RDC link step sees both TUs together — this tests whether `used` keeps the
// symbol alive across the TU boundary.
//
// Compile only (as part of RDC link; do NOT run -S on this file alone — the result
// would show un-finalized IR calls, not real GCN assembly):
//   hipcc --offload-arch=gfx1250 -fgpu-rdc -O2 -std=c++17 -c 14a_callee.cpp \
//         -o build/14_callee.o

#include <hip/hip_runtime.h>

// Variant 1: no attribute — compiler decides at link-time IPO
__device__ float device_dot4_plain(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// Variant 2: noinline — always emitted as a separate callable symbol
__device__ __attribute__((noinline))
float device_dot4_noinline(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// Variant 3: always_inline — merged into caller at link-time IPO
__device__ __attribute__((always_inline))
float device_dot4_ai(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// Variant 4: __attribute__((always_inline)) without the `inline` keyword.
// NOTE: __forceinline__ expands to `inline __attribute__((always_inline))`.
// A C++ `inline` function is only emitted in a TU that uses it, so a callee
// declared __forceinline__ here would not be emitted at all, and the device
// link of a caller in another TU fails with
// "undefined hidden symbol". Use __attribute__((always_inline)) alone for a
// cross-TU callee.
__device__ __attribute__((always_inline))
float device_dot4_fi(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// Variant 5: noinline + used — kept alive even if no kernel calls it
// This function is intentionally NOT called from 14b_caller.cpp in the
// "uncalled" kernel variant, to test cross-TU symbol retention by `used`.
__device__ __attribute__((noinline, used))
float device_dot4_used_ni(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
