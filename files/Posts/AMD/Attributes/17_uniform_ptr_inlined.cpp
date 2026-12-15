// Experiment 17 — Uniform pointer + uniform index, always_inline
//
// What this tests:
//   `table` and `idx` are both uniform: `table` comes straight from the
//   kernarg segment, `idx` is a plain kernel argument. Every lane in the
//   wave computes the identical address `table + idx`. This experiment
//   checks what load instruction the backend picks for that access when the
//   read is inlined and the uniformity is fully visible to the optimizer.
//
// Build:
//   hipcc --offload-arch=gfx1250 -O2 -std=c++17 -S 17_uniform_ptr_inlined.cpp -o build/17_uniform_ptr_inlined.s
//
// Expected assembly: the entire address computation and the load itself stay
// scalar — no VALU instruction is needed at all until the very last step:
//   s_lshl_b64 s[0:1], s[2:3], 2
//   s_add_nc_u64 s[0:1], s[4:5], s[0:1]
//   s_load_b32 s0, s[0:1], 0x0        ← ONE scalar-cache load for the whole wave
//   v_mov_b32_e32 v1, s0              ← broadcast only for the per-lane store
// Contrast with experiment 18 (noinline): the same logical read becomes a
// full per-lane `flat_load_b32`.

#include <hip/hip_runtime.h>

__device__ __attribute__((always_inline))
int read_uniform_ai(const int* __restrict__ table, int idx) {
    return table[idx];
}

__global__ void kernel_ptr_ai(const int* __restrict__ table,
                               int* __restrict__ out,
                               int idx) {
    int v = read_uniform_ai(table, idx);
    out[threadIdx.x] = v;
}
