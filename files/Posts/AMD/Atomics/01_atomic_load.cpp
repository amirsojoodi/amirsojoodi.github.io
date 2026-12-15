// Experiment 01: __hip_atomic_load vs __scoped_atomic_load_n
//
// What this tests:
//   Every valid load memory order (relaxed, acquire, seq_cst) crossed with
//   three memory scopes (workgroup, agent/device, system), for both builtin
//   families. Goal: confirm whether the two families emit identical asm for
//   equivalent scope+order, since both lower through the same internal
//   clang::SyncScope enum (see llvm/include/clang/Basic/SyncScope.h).
//
// Build & disassemble:
//   /opt/rocm-7.14.0/bin/hipcc --offload-arch=gfx950 -O2 -S \
//       01_atomic_load.cpp -o 01_atomic_load.s

#include <hip/hip_runtime.h>

// ---------------------------------------------------------------------------
// __hip_atomic_load — scope: workgroup
// ---------------------------------------------------------------------------
__global__ void hip_load_wg_relaxed(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}
__global__ void hip_load_wg_acquire(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP);
}
__global__ void hip_load_wg_seqcst(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_WORKGROUP);
}

// ---------------------------------------------------------------------------
// __hip_atomic_load — scope: agent
// ---------------------------------------------------------------------------
__global__ void hip_load_agent_relaxed(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_load_agent_acquire(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_load_agent_seqcst(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
}

// ---------------------------------------------------------------------------
// __hip_atomic_load — scope: system
// ---------------------------------------------------------------------------
__global__ void hip_load_sys_relaxed(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void hip_load_sys_acquire(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void hip_load_sys_seqcst(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
}

// ---------------------------------------------------------------------------
// __scoped_atomic_load_n — scope: workgroup
// ---------------------------------------------------------------------------
__global__ void scoped_load_wg_relaxed(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
}
__global__ void scoped_load_wg_acquire(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_WRKGRP);
}
__global__ void scoped_load_wg_seqcst(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_WRKGRP);
}

// ---------------------------------------------------------------------------
// __scoped_atomic_load_n — scope: device
// ---------------------------------------------------------------------------
__global__ void scoped_load_device_relaxed(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_load_device_acquire(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_load_device_seqcst(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_DEVICE);
}

// ---------------------------------------------------------------------------
// __scoped_atomic_load_n — scope: system
// ---------------------------------------------------------------------------
__global__ void scoped_load_sys_relaxed(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}
__global__ void scoped_load_sys_acquire(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}
__global__ void scoped_load_sys_seqcst(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_SYSTEM);
}
