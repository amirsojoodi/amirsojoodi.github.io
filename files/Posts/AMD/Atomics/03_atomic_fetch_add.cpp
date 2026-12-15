// Experiment 03: __hip_atomic_fetch_add vs __scoped_atomic_fetch_add
//
// What this tests:
//   Every valid RMW memory order (relaxed, acquire, release, acq_rel, seq_cst)
//   crossed with three memory scopes (workgroup, agent/device, system), for
//   both builtin families. fetch_add is the representative read-modify-write
//   op — the returned old value is stored to `out` so the atomic isn't
//   optimized into a plain add-to-memory with no return.
//
// Build & disassemble:
//   /opt/rocm-7.14.0/bin/hipcc --offload-arch=gfx950 -O2 -S \
//       03_atomic_fetch_add.cpp -o 03_atomic_fetch_add.s

#include <hip/hip_runtime.h>

// ---------------------------------------------------------------------------
// __hip_atomic_fetch_add — scope: workgroup
// ---------------------------------------------------------------------------
__global__ void hip_fadd_wg_relaxed(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}
__global__ void hip_fadd_wg_acquire(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP);
}
__global__ void hip_fadd_wg_release(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
}
__global__ void hip_fadd_wg_acqrel(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_WORKGROUP);
}
__global__ void hip_fadd_wg_seqcst(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_WORKGROUP);
}

// ---------------------------------------------------------------------------
// __hip_atomic_fetch_add — scope: agent
// ---------------------------------------------------------------------------
__global__ void hip_fadd_agent_relaxed(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_fadd_agent_acquire(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_fadd_agent_release(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_fadd_agent_acqrel(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}
__global__ void hip_fadd_agent_seqcst(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
}

// ---------------------------------------------------------------------------
// __hip_atomic_fetch_add — scope: system
// ---------------------------------------------------------------------------
__global__ void hip_fadd_sys_relaxed(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void hip_fadd_sys_acquire(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void hip_fadd_sys_release(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void hip_fadd_sys_acqrel(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void hip_fadd_sys_seqcst(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
}

// ---------------------------------------------------------------------------
// __scoped_atomic_fetch_add — scope: workgroup
// ---------------------------------------------------------------------------
__global__ void scoped_fadd_wg_relaxed(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
}
__global__ void scoped_fadd_wg_acquire(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_WRKGRP);
}
__global__ void scoped_fadd_wg_release(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_RELEASE, __MEMORY_SCOPE_WRKGRP);
}
__global__ void scoped_fadd_wg_acqrel(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_WRKGRP);
}
__global__ void scoped_fadd_wg_seqcst(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_WRKGRP);
}

// ---------------------------------------------------------------------------
// __scoped_atomic_fetch_add — scope: device
// ---------------------------------------------------------------------------
__global__ void scoped_fadd_device_relaxed(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_fadd_device_acquire(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_fadd_device_release(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_fadd_device_acqrel(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
}
__global__ void scoped_fadd_device_seqcst(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_DEVICE);
}

// ---------------------------------------------------------------------------
// __scoped_atomic_fetch_add — scope: system
// ---------------------------------------------------------------------------
__global__ void scoped_fadd_sys_relaxed(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}
__global__ void scoped_fadd_sys_acquire(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}
__global__ void scoped_fadd_sys_release(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}
__global__ void scoped_fadd_sys_acqrel(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_SYSTEM);
}
__global__ void scoped_fadd_sys_seqcst(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_SYSTEM);
}
