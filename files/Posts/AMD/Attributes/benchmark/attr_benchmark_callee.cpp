// attr_benchmark_callee.cpp — cross-TU callee definitions for RDC benchmark
//
// Compiled separately with -fgpu-rdc and linked with attr_benchmark.cpp.
// Contains the same prefix16 logic as the same-TU variants, but lives in a
// separate translation unit so inlining requires the RDC link-time IPO step.
//
// Three cross-TU variants:
//   prefix16_xtu_plain    — no attribute: compiler decides at link-time IPO
//   prefix16_xtu_fi       — always_inline (without `inline` keyword to avoid
//                            hidden-symbol linkage issues across TUs)
//   prefix16_xtu_ni       — noinline: always a real s_swap_pc_i64 call

#include <hip/hip_runtime.h>

// 16-element prefix (cumulative) sum.
// Each element of vals[] is summed into a running accumulator.
// ~30 FP ops + 16 register reads — heavy enough to make call overhead visible.
static __device__ float prefix16_impl(float* vals) {
    float acc = 0.0f;
    acc += vals[0];  acc += vals[1];  acc += vals[2];  acc += vals[3];
    acc += vals[4];  acc += vals[5];  acc += vals[6];  acc += vals[7];
    acc += vals[8];  acc += vals[9];  acc += vals[10]; acc += vals[11];
    acc += vals[12]; acc += vals[13]; acc += vals[14]; acc += vals[15];
    return acc;
}

// Variant: no attribute — IPO at link time decides
__device__ float prefix16_xtu_plain(float* vals) {
    return prefix16_impl(vals);
}

__device__ __attribute__((used))
float prefix16_xtu_plain_used(float* vals) {
    return prefix16_impl(vals);
}

// Variant: always_inline (without `inline` keyword)
// Note: `__forceinline__` = `inline __attribute__((always_inline))`
// A C++ `inline` function is only emitted in a TU that uses it, so the
// cross-TU reference would be undefined at device link time.
// Using __attribute__((always_inline)) alone avoids this issue.
__device__ __attribute__((always_inline))
float prefix16_xtu_fi(float* vals) {
    return prefix16_impl(vals);
}

__device__ __attribute__((always_inline, used))
float prefix16_xtu_fi_used(float* vals) {
    return prefix16_impl(vals);
}

// Variant: noinline — always a real call across TU boundary
__device__ __attribute__((noinline))
float prefix16_xtu_ni(float* vals) {
    return prefix16_impl(vals);
}

__device__ __attribute__((noinline, used))
float prefix16_xtu_ni_used(float* vals) {
    return prefix16_impl(vals);
}
