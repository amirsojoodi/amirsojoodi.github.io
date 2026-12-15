// Experiment 19 — Uniform branch condition, always_inline
//
// What this tests:
//   `a` and `b` are both plain kernel arguments (uniform); `r = a*b+1` is
//   therefore provably uniform too, with no per-lane data involved anywhere.
//   `if (r > 0)` is consequently a uniform branch: every lane in the wave is
//   guaranteed to take the same side. This is the cleanest possible case for
//   the AMDGPU backend to emit a plain scalar branch instead of the general
//   divergent-branch sequence (EXEC-mask compare + save/restore).
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 19_uniform_branch_inlined.cpp -o build/19_uniform_branch_inlined.s
//
// Expected assembly: the multiply and the branch condition both stay scalar:
//   s_mul_i32 s2, s3, s2
//   s_cmp_lt_i32 s2, 0
//   s_cbranch_scc1 .LBB0_2      ← plain scalar branch, EXEC is never touched
// No vector compare, no EXEC save/restore — because the compiler can prove,
// from the whole (inlined) function body, that the branch is uniform.

#include <hip/hip_runtime.h>

__device__ __attribute__((always_inline))
int pure_uniform_ai(int a, int b) { return a * b + 1; }

__global__ void kernel_pure_ai(int* __restrict__ out, int a, int b) {
    int r = pure_uniform_ai(a, b);
    if (r > 0) {
        out[threadIdx.x] = r;
    }
}
