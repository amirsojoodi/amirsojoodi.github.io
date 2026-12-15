// attr_benchmark.cpp — Device function attribute performance benchmark
//
// Measures the actual cycle cost of calling a __device__ function with
// different attributes. Uses wall_clock64() inside the kernel for
// cycle-accurate measurement of the function itself (not coarse kernel timing).
//
// Kernel configurations: 1 workgroup (blocks=1), varying threads per block.
// Thread counts: 1, 4, 16, 64, 256, 1024 — sweep from 1 lane to a full wavefront.
//
// Build targets:
//   attr_benchmark_singletu  — same-TU variants (baseline, forceinline, noinline,
//                              and each combined with __attribute__((used)))
//   attr_benchmark_rdc       — adds cross-TU variants via -fgpu-rdc
//                              (requires attr_benchmark_callee.cpp)
//
// Each attribute call is repeated --inner (default 100) times per kernel
// launch behind an optimizer barrier (see clobber() below) so every variant
// does real, non-collapsible work on every call; the reported cycle count is
// the mean over all calls/threads/launches.
//
// Usage:
//   ./attr_benchmark_singletu --variant baseline --threads 256 --warmup 20 --iters 100
//   ./attr_benchmark_rdc      --variant xtu_plain --threads 64 --warmup 20 --iters 100
//
// Output (CSV, one row per invocation):
//   variant, threads, blocks, N, mean_cycles, min_cycles, max_cycles, clk_khz, latency_ns

#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#include <string>
#include <cassert>

// ---------------------------------------------------------------------------
// Optimizer barrier
//
// The prefix16 body below is *linear* in vals[]: bench_kernel's inner loop
// only ever mutates one element by +1.0f per iteration, so a sum-of-16
// closed form lets an optimizer that can see across the call boundary
// (i.e. any inlined variant) collapse the *entire* repeated-call loop into
// a handful of instructions — it can prove the whole loop's result
// algebraically instead of ever executing the 15-add chain per call. That
// makes an inlined variant's measured time reflect "how well could the
// optimizer delete this benchmark" rather than "how much does the call
// cost" — nothing to do with the call/inline attribute itself.
//
// clobber() is a standard DoNotOptimize/ClobberMemory-style barrier: an
// empty inline-asm block with a "+v" (read-write VGPR) constraint forces
// the compiler to treat the value as opaque/unknown past this point,
// without emitting any real instructions. Applied identically to every
// variant's caller-side loop, it blocks the cross-call algebraic collapse
// while adding zero cost of its own, so every variant is forced to
// actually execute the call's body on every iteration.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void clobber(float& v) {
    asm volatile("" : "+v"(v));
}

// ---------------------------------------------------------------------------
// Device function variants — same-TU
// ---------------------------------------------------------------------------

// 16-element prefix (cumulative) sum: ~30 FP adds, register-bound.
// Identical body for all variants; only the attribute(s) differ.

__device__ float prefix16_baseline(float* vals) {
    float acc = 0.0f;
    acc += vals[0];  acc += vals[1];  acc += vals[2];  acc += vals[3];
    acc += vals[4];  acc += vals[5];  acc += vals[6];  acc += vals[7];
    acc += vals[8];  acc += vals[9];  acc += vals[10]; acc += vals[11];
    acc += vals[12]; acc += vals[13]; acc += vals[14]; acc += vals[15];
    return acc;
}

__device__ __attribute__((used))
float prefix16_baseline_used(float* vals) {
    float acc = 0.0f;
    acc += vals[0];  acc += vals[1];  acc += vals[2];  acc += vals[3];
    acc += vals[4];  acc += vals[5];  acc += vals[6];  acc += vals[7];
    acc += vals[8];  acc += vals[9];  acc += vals[10]; acc += vals[11];
    acc += vals[12]; acc += vals[13]; acc += vals[14]; acc += vals[15];
    return acc;
}

__device__ __forceinline__
float prefix16_fi(float* vals) {
    float acc = 0.0f;
    acc += vals[0];  acc += vals[1];  acc += vals[2];  acc += vals[3];
    acc += vals[4];  acc += vals[5];  acc += vals[6];  acc += vals[7];
    acc += vals[8];  acc += vals[9];  acc += vals[10]; acc += vals[11];
    acc += vals[12]; acc += vals[13]; acc += vals[14]; acc += vals[15];
    return acc;
}

__device__ __forceinline__ __attribute__((used))
float prefix16_fi_used(float* vals) {
    float acc = 0.0f;
    acc += vals[0];  acc += vals[1];  acc += vals[2];  acc += vals[3];
    acc += vals[4];  acc += vals[5];  acc += vals[6];  acc += vals[7];
    acc += vals[8];  acc += vals[9];  acc += vals[10]; acc += vals[11];
    acc += vals[12]; acc += vals[13]; acc += vals[14]; acc += vals[15];
    return acc;
}

__device__ __attribute__((noinline))
float prefix16_ni(float* vals) {
    float acc = 0.0f;
    acc += vals[0];  acc += vals[1];  acc += vals[2];  acc += vals[3];
    acc += vals[4];  acc += vals[5];  acc += vals[6];  acc += vals[7];
    acc += vals[8];  acc += vals[9];  acc += vals[10]; acc += vals[11];
    acc += vals[12]; acc += vals[13]; acc += vals[14]; acc += vals[15];
    return acc;
}

__device__ __attribute__((noinline, used))
float prefix16_ni_used(float* vals) {
    float acc = 0.0f;
    acc += vals[0];  acc += vals[1];  acc += vals[2];  acc += vals[3];
    acc += vals[4];  acc += vals[5];  acc += vals[6];  acc += vals[7];
    acc += vals[8];  acc += vals[9];  acc += vals[10]; acc += vals[11];
    acc += vals[12]; acc += vals[13]; acc += vals[14]; acc += vals[15];
    return acc;
}

// ---------------------------------------------------------------------------
// Cross-TU declarations (only active when ENABLE_CROSS_TU is defined,
// which is set by the RDC build, see the post)
// ---------------------------------------------------------------------------
#ifdef ENABLE_CROSS_TU
extern __device__ float prefix16_xtu_plain(float* vals);
extern __device__ float prefix16_xtu_plain_used(float* vals);
extern __device__ float prefix16_xtu_fi(float* vals);
extern __device__ float prefix16_xtu_fi_used(float* vals);
extern __device__ float prefix16_xtu_ni(float* vals);
extern __device__ float prefix16_xtu_ni_used(float* vals);
#endif

// ---------------------------------------------------------------------------
// Benchmark kernel template
//
// Each thread:
//   1. Initialises a 16-element vals[] array from d_in (offset by thread id)
//   2. Records start = wall_clock64()
//   3. Calls the device function (repeated iters times to amortize clock noise)
//   4. Records end = wall_clock64()
//   5. Writes (end - start) / iters to d_cycles[tid]
//   6. Uses the result (stores to d_out) to prevent dead-code elimination
// ---------------------------------------------------------------------------

// Function pointer type for the device function (used as template parameter
// via an explicit specialisation per variant — avoids function pointers which
// can inhibit inlining on AMD GPUs).
enum class Variant {
    Baseline,    BaselineUsed,
    ForceInline, ForceInlineUsed,
    NoInline,    NoInlineUsed,
    XtuPlain,    XtuPlainUsed,
    XtuFI,       XtuFIUsed,
    XtuNI,       XtuNIUsed
};

template<Variant V>
__global__ void bench_kernel(
    const float* __restrict__ d_in,
    float*       __restrict__ d_out,
    uint64_t*    __restrict__ d_cycles,
    int N, int iters
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    // Initialise vals[] from input (prevent compiler from hoisting computation)
    float vals[16];
    float base = d_in[tid];
    for (int j = 0; j < 16; j++) vals[j] = base + (float)j;

    uint64_t start = wall_clock64();

    float result = 0.0f;
    for (int it = 0; it < iters; it++) {
        // Mutate vals slightly each iter so the compiler can't hoist the call
        vals[it & 15] += 1.0f;

        // Break the cross-iteration algebraic chain (see clobber() comment
        // above) so every variant, inlined or not, does real work per call.
        #pragma unroll
        for (int j = 0; j < 16; j++) clobber(vals[j]);

        if constexpr (V == Variant::Baseline)        result += prefix16_baseline(vals);
        if constexpr (V == Variant::BaselineUsed)    result += prefix16_baseline_used(vals);
        if constexpr (V == Variant::ForceInline)     result += prefix16_fi(vals);
        if constexpr (V == Variant::ForceInlineUsed) result += prefix16_fi_used(vals);
        if constexpr (V == Variant::NoInline)        result += prefix16_ni(vals);
        if constexpr (V == Variant::NoInlineUsed)    result += prefix16_ni_used(vals);
#ifdef ENABLE_CROSS_TU
        if constexpr (V == Variant::XtuPlain)        result += prefix16_xtu_plain(vals);
        if constexpr (V == Variant::XtuPlainUsed)    result += prefix16_xtu_plain_used(vals);
        if constexpr (V == Variant::XtuFI)           result += prefix16_xtu_fi(vals);
        if constexpr (V == Variant::XtuFIUsed)       result += prefix16_xtu_fi_used(vals);
        if constexpr (V == Variant::XtuNI)           result += prefix16_xtu_ni(vals);
        if constexpr (V == Variant::XtuNIUsed)       result += prefix16_xtu_ni_used(vals);
#endif

        clobber(result);
    }

    uint64_t end = wall_clock64();

    d_out[tid]    = result;
    d_cycles[tid] = end - start;  // total cycles for iters calls
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

static uint64_t get_clk_khz() {
    int dev = 0;
    hipGetDevice(&dev);
    uint64_t khz = 0;
    if (hipDeviceGetAttribute((int*)&khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess) {
        hipDeviceProp_t prop;
        hipGetDeviceProperties(&prop, dev);
        khz = (uint64_t)prop.clockRate;  // fallback: shader clock in kHz
    }
    return khz ? khz : 1000000ULL;  // guard against 0
}

static void run_variant(
    const std::string& variant,
    int threads, int blocks, int iters_inner, int warmup, int iters_outer,
    bool csv
) {
    int N = threads * blocks;
    uint64_t clk_khz = get_clk_khz();

    float*    d_in  = nullptr;
    float*    d_out = nullptr;
    uint64_t* d_cyc = nullptr;
    hipMalloc(&d_in,  N * sizeof(float));
    hipMalloc(&d_out, N * sizeof(float));
    hipMalloc(&d_cyc, N * sizeof(uint64_t));

    // Initialise input
    std::vector<float> h_in(N, 1.0f);
    hipMemcpy(d_in, h_in.data(), N * sizeof(float), hipMemcpyHostToDevice);

    dim3 grid(blocks), block(threads);

    // Lambda to dispatch the right template instantiation
    auto dispatch = [&]() {
        if (variant == "baseline")
            hipLaunchKernelGGL((bench_kernel<Variant::Baseline>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
        else if (variant == "baseline_used")
            hipLaunchKernelGGL((bench_kernel<Variant::BaselineUsed>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
        else if (variant == "forceinline")
            hipLaunchKernelGGL((bench_kernel<Variant::ForceInline>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
        else if (variant == "forceinline_used")
            hipLaunchKernelGGL((bench_kernel<Variant::ForceInlineUsed>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
        else if (variant == "noinline")
            hipLaunchKernelGGL((bench_kernel<Variant::NoInline>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
        else if (variant == "noinline_used")
            hipLaunchKernelGGL((bench_kernel<Variant::NoInlineUsed>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
#ifdef ENABLE_CROSS_TU
        else if (variant == "xtu_plain")
            hipLaunchKernelGGL((bench_kernel<Variant::XtuPlain>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
        else if (variant == "xtu_plain_used")
            hipLaunchKernelGGL((bench_kernel<Variant::XtuPlainUsed>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
        else if (variant == "xtu_fi")
            hipLaunchKernelGGL((bench_kernel<Variant::XtuFI>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
        else if (variant == "xtu_fi_used")
            hipLaunchKernelGGL((bench_kernel<Variant::XtuFIUsed>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
        else if (variant == "xtu_ni")
            hipLaunchKernelGGL((bench_kernel<Variant::XtuNI>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
        else if (variant == "xtu_ni_used")
            hipLaunchKernelGGL((bench_kernel<Variant::XtuNIUsed>), grid, block, 0, 0,
                               d_in, d_out, d_cyc, N, iters_inner);
#endif
        else {
            fprintf(stderr, "Unknown variant: %s\n", variant.c_str());
            exit(1);
        }
    };

    // Warmup
    for (int i = 0; i < warmup; i++) dispatch();
    hipDeviceSynchronize();

    // Measurement: collect min_cycles across iters_outer kernel launches
    std::vector<uint64_t> h_cyc(N);
    std::vector<uint64_t> min_cyc(N, UINT64_MAX);
    std::vector<uint64_t> max_cyc(N, 0);
    std::vector<uint64_t> sum_cyc(N, 0);

    for (int i = 0; i < iters_outer; i++) {
        dispatch();
        hipDeviceSynchronize();
        hipMemcpy(h_cyc.data(), d_cyc, N * sizeof(uint64_t), hipMemcpyDeviceToHost);
        for (int t = 0; t < N; t++) {
            uint64_t c = h_cyc[t];
            if (c < min_cyc[t]) min_cyc[t] = c;
            if (c > max_cyc[t]) max_cyc[t] = c;
            sum_cyc[t] += c;
        }
    }

    // Global reduction across threads: take min of per-thread minimums.
    // global_mean averages over every thread and every outer launch — this
    // (not global_min) is the headline metric: with the optimizer barrier in
    // place every call does real, uniform work, so the mean is the
    // representative per-call cost; min/max are kept as a noise-floor check.
    uint64_t global_min = *std::min_element(min_cyc.begin(), min_cyc.end());
    uint64_t global_max = *std::max_element(max_cyc.begin(), max_cyc.end());
    uint64_t global_sum = 0;
    for (uint64_t v : sum_cyc) global_sum += v;
    uint64_t global_mean = global_sum / ((uint64_t)N * iters_outer);

    // Cycles are for iters_inner calls — divide to get per-call latency
    uint64_t min_per_call  = global_min  / (uint64_t)iters_inner;
    uint64_t mean_per_call = global_mean / (uint64_t)iters_inner;
    uint64_t max_per_call  = global_max  / (uint64_t)iters_inner;

    // Convert cycles → nanoseconds:  ns = cycles * 1e6 / clk_khz
    double latency_ns = (double)mean_per_call * 1e6 / (double)clk_khz;

    if (csv) {
        printf("%s,%d,%d,%d,%lu,%lu,%lu,%lu,%.3f\n",
               variant.c_str(), threads, blocks, N,
               mean_per_call, min_per_call, max_per_call,
               clk_khz, latency_ns);
    } else {
        printf("variant=%-12s  threads=%4d  blocks=%d  N=%d\n"
               "  mean_cycles/call=%-8lu  min=%-8lu  max=%-8lu\n"
               "  clk_khz=%lu  latency_ns=%.3f\n",
               variant.c_str(), threads, blocks, N,
               mean_per_call, min_per_call, max_per_call,
               clk_khz, latency_ns);
    }

    hipFree(d_in);
    hipFree(d_out);
    hipFree(d_cyc);
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    std::string variant = "baseline";
    int threads = 64;
    int blocks  = 1;
    int warmup  = 20;
    int iters   = 100;
    int iters_inner = 100; // repeated calls per kernel launch (amortizes clock noise)
    bool csv    = false;
    bool header = false;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--variant")  && i+1 < argc) variant = argv[++i];
        else if (!strcmp(argv[i], "--threads")  && i+1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--blocks")   && i+1 < argc) blocks  = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup")   && i+1 < argc) warmup  = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters")    && i+1 < argc) iters   = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inner")    && i+1 < argc) iters_inner = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--csv"))     csv    = true;
        else if (!strcmp(argv[i], "--header"))  header = true;
    }

    if (header)
        printf("variant,threads,blocks,N,mean_cycles,min_cycles,max_cycles,clk_khz,latency_ns\n");
    else
        run_variant(variant, threads, blocks, iters_inner, warmup, iters, csv);

    return 0;
}
