// Experiment 02: __hip_atomic_store vs __scoped_atomic_store_n
//
// What this tests:
//   Every valid store memory order (relaxed, release, seq_cst) crossed with
//   three memory scopes (workgroup, agent/device, system), for both builtin
//   families.
//
// Build & disassemble:
//   /opt/rocm-7.14.0/bin/hipcc --offload-arch=gfx950 -O2 -S \
//       02_atomic_store.cpp -o 02_atomic_store.s

#include <hip/hip_runtime.h>

// ---------------------------------------------------------------------------
// __hip_atomic_store — scope: workgroup
// ---------------------------------------------------------------------------
__global__ void hip_store_wg_relaxed(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}
__global__ void hip_store_wg_release(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
}
__global__ void hip_store_wg_seqcst(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_WORKGROUP);
}

// ---------------------------------------------------------------------------
// __hip_atomic_store — scope: agent
// ---------------------------------------------------------------------------
__global__ void hip_store_agent_relaxed(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_store_agent_release(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_store_agent_seqcst(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
}

// ---------------------------------------------------------------------------
// __hip_atomic_store — scope: system
// ---------------------------------------------------------------------------
__global__ void hip_store_sys_relaxed(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void hip_store_sys_release(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void hip_store_sys_seqcst(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
}

// ---------------------------------------------------------------------------
// __scoped_atomic_store_n — scope: workgroup
// ---------------------------------------------------------------------------
__global__ void scoped_store_wg_relaxed(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
}
__global__ void scoped_store_wg_release(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_RELEASE, __MEMORY_SCOPE_WRKGRP);
}
__global__ void scoped_store_wg_seqcst(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_WRKGRP);
}

// ---------------------------------------------------------------------------
// __scoped_atomic_store_n — scope: device
// ---------------------------------------------------------------------------
__global__ void scoped_store_device_relaxed(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_store_device_release(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_store_device_seqcst(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_DEVICE);
}

// ---------------------------------------------------------------------------
// __scoped_atomic_store_n — scope: system
// ---------------------------------------------------------------------------
__global__ void scoped_store_sys_relaxed(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}
__global__ void scoped_store_sys_release(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}
__global__ void scoped_store_sys_seqcst(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_SYSTEM);
}
