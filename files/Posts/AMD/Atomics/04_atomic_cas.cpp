// Experiment 04: __hip_atomic_compare_exchange_strong vs __scoped_atomic_compare_exchange_n
//
// What this tests:
//   Five success/failure order pairs (relaxed/relaxed, acquire/acquire,
//   release/relaxed, acq_rel/acquire, seq_cst/seq_cst) crossed with three
//   memory scopes, for both builtin families. Per C11 7.17.7.4, the failure
//   order may not be release or acq_rel, and may not be stronger than the
//   success order — the pairs below are the ones that satisfy that rule at
//   each success-order strength.
//
//   __hip_atomic_compare_exchange_strong(ptr, &expected, desired, succ, fail, scope)
//   __scoped_atomic_compare_exchange_n(ptr, &expected, desired, weak, succ, fail, scope)
//   The scoped variant takes an explicit `weak` flag (0 = strong, matching
//   the GCC __atomic_compare_exchange_n convention) instead of a separate
//   _strong/_weak function name.
//
// Build & disassemble:
//   /opt/rocm-7.14.0/bin/hipcc --offload-arch=gfx950 -O2 -S \
//       04_atomic_cas.cpp -o 04_atomic_cas.s

#include <hip/hip_runtime.h>

// ---------------------------------------------------------------------------
// __hip_atomic_compare_exchange_strong — scope: workgroup
// ---------------------------------------------------------------------------
__global__ void hip_cas_wg_rlx_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    out[0] = e;
}
__global__ void hip_cas_wg_acq_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP);
    out[0] = e;
}
__global__ void hip_cas_wg_rel_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    out[0] = e;
}
__global__ void hip_cas_wg_acqrel_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP);
    out[0] = e;
}
__global__ void hip_cas_wg_seqcst_seqcst(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_WORKGROUP);
    out[0] = e;
}

// ---------------------------------------------------------------------------
// __hip_atomic_compare_exchange_strong — scope: agent
// ---------------------------------------------------------------------------
__global__ void hip_cas_agent_rlx_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    out[0] = e;
}
__global__ void hip_cas_agent_acq_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    out[0] = e;
}
__global__ void hip_cas_agent_rel_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    out[0] = e;
}
__global__ void hip_cas_agent_acqrel_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    out[0] = e;
}
__global__ void hip_cas_agent_seqcst_seqcst(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
    out[0] = e;
}

// ---------------------------------------------------------------------------
// __hip_atomic_compare_exchange_strong — scope: system
// ---------------------------------------------------------------------------
__global__ void hip_cas_sys_rlx_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    out[0] = e;
}
__global__ void hip_cas_sys_acq_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    out[0] = e;
}
__global__ void hip_cas_sys_rel_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    out[0] = e;
}
__global__ void hip_cas_sys_acqrel_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    out[0] = e;
}
__global__ void hip_cas_sys_seqcst_seqcst(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
    out[0] = e;
}

// ---------------------------------------------------------------------------
// __scoped_atomic_compare_exchange_n — scope: workgroup
// ---------------------------------------------------------------------------
__global__ void scoped_cas_wg_rlx_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
    out[0] = e;
}
__global__ void scoped_cas_wg_acq_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_WRKGRP);
    out[0] = e;
}
__global__ void scoped_cas_wg_rel_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
    out[0] = e;
}
__global__ void scoped_cas_wg_acqrel_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_WRKGRP);
    out[0] = e;
}
__global__ void scoped_cas_wg_seqcst_seqcst(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_WRKGRP);
    out[0] = e;
}

// ---------------------------------------------------------------------------
// __scoped_atomic_compare_exchange_n — scope: device
// ---------------------------------------------------------------------------
__global__ void scoped_cas_device_rlx_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    out[0] = e;
}
__global__ void scoped_cas_device_acq_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    out[0] = e;
}
__global__ void scoped_cas_device_rel_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    out[0] = e;
}
__global__ void scoped_cas_device_acqrel_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    out[0] = e;
}
__global__ void scoped_cas_device_seqcst_seqcst(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_DEVICE);
    out[0] = e;
}

// ---------------------------------------------------------------------------
// __scoped_atomic_compare_exchange_n — scope: system
// ---------------------------------------------------------------------------
__global__ void scoped_cas_sys_rlx_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    out[0] = e;
}
__global__ void scoped_cas_sys_acq_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    out[0] = e;
}
__global__ void scoped_cas_sys_rel_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
    out[0] = e;
}
__global__ void scoped_cas_sys_acqrel_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    out[0] = e;
}
__global__ void scoped_cas_sys_seqcst_seqcst(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_SYSTEM);
    out[0] = e;
}
