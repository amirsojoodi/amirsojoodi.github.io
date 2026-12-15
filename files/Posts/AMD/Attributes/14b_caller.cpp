// Experiment 14 — Cross-TU caller (extern declarations + kernels)
//
// This file declares the __device__ functions defined in 14a_callee.cpp via
// `extern __device__` and provides the __global__ kernels that call them.
//
// Must be compiled with -fgpu-rdc and linked with 14a_callee.cpp:
//   hipcc --offload-arch=gfx1250 -fgpu-rdc -O2 -std=c++17 -c 14b_caller.cpp \
//         -o build/14_caller.o
//
// The final ISA (post RDC link) is inspected via:
//   clang-offload-bundler -unbundle ... | clang++ -x ir -S -mcpu=gfx1250
// (see build.sh)
//
// Six kernel variants — one per callee attribute, plus one "uncalled" variant
// that does NOT call device_dot4_used_ni (to test cross-TU `used` retention):
//
// kernel_xtu_plain          — calls device_dot4_plain (IPO decides)
// kernel_xtu_noinline       — calls device_dot4_noinline (s_swap_pc_i64 expected)
// kernel_xtu_always_inline  — calls device_dot4_ai (inlined at link expected)
// kernel_xtu_forceinline    — calls device_dot4_fi (inlined at link expected)
// kernel_xtu_used_ni_called — calls device_dot4_used_ni (s_swap_pc_i64 expected)
// kernel_xtu_no_callers     — calls nothing; device_dot4_used_ni is not called
//                             from ANY kernel in this TU — tests `used` survival

#include <hip/hip_runtime.h>

// Forward declarations for functions defined in 14a_callee.cpp
extern __device__ float device_dot4_plain(float4 a, float4 b);
extern __device__ float device_dot4_noinline(float4 a, float4 b);
extern __device__ float device_dot4_ai(float4 a, float4 b);
extern __device__ float device_dot4_fi(float4 a, float4 b);
extern __device__ float device_dot4_used_ni(float4 a, float4 b);

// Macro to reduce boilerplate — all kernels have the same signature
#define MAKE_XTU_KERNEL(KNAME, CALLEE)                                     \
__global__ void KNAME(const float4* __restrict__ A,                        \
                       const float4* __restrict__ B,                        \
                       float* __restrict__ C, int n) {                      \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                         \
    if (i < n) C[i] = CALLEE(A[i], B[i]);                                  \
}

MAKE_XTU_KERNEL(kernel_xtu_plain,         device_dot4_plain)
MAKE_XTU_KERNEL(kernel_xtu_noinline,      device_dot4_noinline)
MAKE_XTU_KERNEL(kernel_xtu_always_inline, device_dot4_ai)
MAKE_XTU_KERNEL(kernel_xtu_forceinline,   device_dot4_fi)
MAKE_XTU_KERNEL(kernel_xtu_used_ni_called, device_dot4_used_ni)

// This kernel does NOT call device_dot4_used_ni — it is a placeholder that
// does trivial work. Since no kernel in this TU calls device_dot4_used_ni,
// only the `used` attribute in 14a_callee.cpp keeps that symbol alive in the
// final linked binary.
__global__ void kernel_xtu_no_callers(const float4* __restrict__ A,
                                       float* __restrict__ C,
                                       int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        // Simple identity copy — no cross-TU call here
        C[i] = A[i].x + A[i].y + A[i].z + A[i].w;
}
