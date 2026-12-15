// Experiment 05: cluster scope — __HIP_MEMORY_SCOPE_CLUSTER vs __MEMORY_SCOPE_CLUSTR
//
// What this tests:
//   Cluster is the newest scope value in both models (HIP=6, generic=5). It
//   is only meaningful on targets with workgroup clusters (e.g. gfx1250);
//   elsewhere LLVM treats it like agent scope. This file compiles the same full load/store/
//   fetch_add/CAS order matrix as experiments 01-04, but pinned to cluster
//   scope only, in its own translation unit so a compile failure here (e.g.
//   "cluster scope not supported on this target") doesn't block the other
//   experiments.
//
// Build & disassemble:
//   /opt/rocm-7.14.0/bin/hipcc --offload-arch=gfx950 -O2 -S \
//       05_atomic_cluster_scope.cpp -o 05_atomic_cluster_scope.s

#include <hip/hip_runtime.h>

// ---------------------------------------------------------------------------
// load
// ---------------------------------------------------------------------------
__global__ void hip_load_cluster_relaxed(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_CLUSTER);
}
__global__ void hip_load_cluster_acquire(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_CLUSTER);
}
__global__ void hip_load_cluster_seqcst(int* in, int* out) {
    out[0] = __hip_atomic_load(in, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_CLUSTER);
}
__global__ void scoped_load_cluster_relaxed(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_RELAXED, __MEMORY_SCOPE_CLUSTR);
}
__global__ void scoped_load_cluster_acquire(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_CLUSTR);
}
__global__ void scoped_load_cluster_seqcst(int* in, int* out) {
    out[0] = __scoped_atomic_load_n(in, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_CLUSTR);
}

// ---------------------------------------------------------------------------
// store
// ---------------------------------------------------------------------------
__global__ void hip_store_cluster_relaxed(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_CLUSTER);
}
__global__ void hip_store_cluster_release(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_CLUSTER);
}
__global__ void hip_store_cluster_seqcst(int* out, int val) {
    __hip_atomic_store(out, val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_CLUSTER);
}
__global__ void scoped_store_cluster_relaxed(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_CLUSTR);
}
__global__ void scoped_store_cluster_release(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_RELEASE, __MEMORY_SCOPE_CLUSTR);
}
__global__ void scoped_store_cluster_seqcst(int* out, int val) {
    __scoped_atomic_store_n(out, val, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_CLUSTR);
}

// ---------------------------------------------------------------------------
// fetch_add
// ---------------------------------------------------------------------------
__global__ void hip_fadd_cluster_relaxed(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_CLUSTER);
}
__global__ void hip_fadd_cluster_acquire(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_CLUSTER);
}
__global__ void hip_fadd_cluster_release(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_CLUSTER);
}
__global__ void hip_fadd_cluster_acqrel(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_CLUSTER);
}
__global__ void hip_fadd_cluster_seqcst(int* ptr, int val, int* out) {
    out[0] = __hip_atomic_fetch_add(ptr, val, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_CLUSTER);
}
__global__ void scoped_fadd_cluster_relaxed(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_RELAXED, __MEMORY_SCOPE_CLUSTR);
}
__global__ void scoped_fadd_cluster_acquire(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_CLUSTR);
}
__global__ void scoped_fadd_cluster_release(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_RELEASE, __MEMORY_SCOPE_CLUSTR);
}
__global__ void scoped_fadd_cluster_acqrel(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_CLUSTR);
}
__global__ void scoped_fadd_cluster_seqcst(int* ptr, int val, int* out) {
    out[0] = __scoped_atomic_fetch_add(ptr, val, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_CLUSTR);
}

// ---------------------------------------------------------------------------
// compare_exchange
// ---------------------------------------------------------------------------
__global__ void hip_cas_cluster_rlx_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_CLUSTER);
    out[0] = e;
}
__global__ void hip_cas_cluster_acq_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_CLUSTER);
    out[0] = e;
}
__global__ void hip_cas_cluster_rel_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_CLUSTER);
    out[0] = e;
}
__global__ void hip_cas_cluster_acqrel_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_CLUSTER);
    out[0] = e;
}
__global__ void hip_cas_cluster_seqcst_seqcst(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __hip_atomic_compare_exchange_strong(ptr, &e, desired, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_CLUSTER);
    out[0] = e;
}
__global__ void scoped_cas_cluster_rlx_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __MEMORY_SCOPE_CLUSTR);
    out[0] = e;
}
__global__ void scoped_cas_cluster_acq_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_CLUSTR);
    out[0] = e;
}
__global__ void scoped_cas_cluster_rel_rlx(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __MEMORY_SCOPE_CLUSTR);
    out[0] = e;
}
__global__ void scoped_cas_cluster_acqrel_acq(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_CLUSTR);
    out[0] = e;
}
__global__ void scoped_cas_cluster_seqcst_seqcst(int* ptr, int expected, int desired, int* out) {
    int e = expected;
    __scoped_atomic_compare_exchange_n(ptr, &e, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST, __MEMORY_SCOPE_CLUSTR);
    out[0] = e;
}
