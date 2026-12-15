// What __threadfence_system() compiles to on gfx1250.
// Compile only, never run:
//   hipcc --offload-arch=gfx1250 -O2 --cuda-device-only -S 07_threadfence_system.cpp -o 07_threadfence_system.s
//   grep -E "global_wb|global_inv|s_wait_" 07_threadfence_system.s

#include <hip/hip_runtime.h>

__global__ void fence_only() {
    __threadfence_system();
}
