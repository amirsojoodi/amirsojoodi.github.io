// Experiment 06: generic (flat) pointer vs explicit global-address-space pointer
//
// What this tests:
//   Library code (e.g. rocSHMEM's symmetric heap) passes plain
//   generic-address-space `T*` pointers at the C++ level. This checks whether
//   __scoped_atomic_* needs an explicit `address_space(1)` (global) cast to
//   get global_atomic_* codegen, or whether -O2's infer-address-spaces pass
//   already normalizes a generic pointer down to global for both builtin
//   families equally. Scope fixed to agent/device; orders cover relaxed / acq_rel / seq_cst.
//
// Build & disassemble:
//   /opt/rocm-7.14.0/bin/hipcc --offload-arch=gfx950 -O2 -S \
//       06_atomic_address_space.cpp -o 06_atomic_address_space.s

#include <hip/hip_runtime.h>

using global_int_ptr = int __attribute__((address_space(1)))*;

// ---------------------------------------------------------------------------
// __hip_atomic_fetch_add — generic pointer (as passed by the HIP kernel ABI)
// ---------------------------------------------------------------------------
__global__ void hip_fadd_generic_relaxed(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_fadd_generic_acqrel(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_fadd_generic_seqcst(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
}

// ---------------------------------------------------------------------------
// __hip_atomic_fetch_add — explicit global address space
// ---------------------------------------------------------------------------
__global__ void hip_fadd_global_relaxed(int* ptr, int val, int* out) {
    global_int_ptr gptr = (global_int_ptr)ptr;
    out[0] = __hip_atomic_fetch_add(gptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_fadd_global_acqrel(int* ptr, int val, int* out) {
    global_int_ptr gptr = (global_int_ptr)ptr;
    out[0] = __hip_atomic_fetch_add(gptr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_fadd_global_seqcst(int* ptr, int val, int* out) {
    global_int_ptr gptr = (global_int_ptr)ptr;
    out[0] = __hip_atomic_fetch_add(gptr, val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
}

// ---------------------------------------------------------------------------
// __scoped_atomic_fetch_add — generic pointer
// ---------------------------------------------------------------------------
__global__ void scoped_fadd_generic_relaxed(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_fadd_generic_acqrel(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_fadd_generic_seqcst(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_DEVICE);
}

// ---------------------------------------------------------------------------
// __scoped_atomic_fetch_add — explicit global address space
// ---------------------------------------------------------------------------
__global__ void scoped_fadd_global_relaxed(int* ptr, int val, int* out) {
    global_int_ptr gptr = (global_int_ptr)ptr;
    out[0] = __scoped_atomic_fetch_add(gptr, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_fadd_global_acqrel(int* ptr, int val, int* out) {
    global_int_ptr gptr = (global_int_ptr)ptr;
    out[0] = __scoped_atomic_fetch_add(gptr, val, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_fadd_global_seqcst(int* ptr, int val, int* out) {
    global_int_ptr gptr = (global_int_ptr)ptr;
    out[0] = __scoped_atomic_fetch_add(gptr, val, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_DEVICE);
}
