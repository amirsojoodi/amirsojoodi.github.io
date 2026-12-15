// tensor_load_to_lds followed by tensor_store_from_lds with the same descriptor.
// Compile only, never run:
//   hipcc --offload-arch=gfx1250 -O2 --cuda-device-only -S 02_load_and_store.cpp -o 02_load_and_store.s
//   grep -E "tensor|s_wait_tensor" 02_load_and_store.s

#include <hip/hip_runtime.h>

__global__ void tdm_load_and_store() {
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    using i32x8_t = int32_t  __attribute__((ext_vector_type(8)));
    using i32x4_t = int32_t  __attribute__((ext_vector_type(4)));

    u32x4_t g0{1u, 0u, 0u, (2u << 30)};

    // 64-element × 1-row tile of fp16 (128 bytes total)
    i32x8_t g1{};
    g1[0] = (1 << 16);    // data_size=1 (fp16)
    g1[1] = (64 << 16);   // tensor_dim0 lo = 64
    g1[2] = (1 << 16);    // tensor_dim1 lo = 1
    g1[3] = (64 << 16);   // tile_dim0 = 64
    g1[4] = 1;            // tile_dim1 = 1
    g1[5] = 64;           // stride_dim0
    g1[6] = 64;           // stride_dim1
    g1[7] = 0;

    i32x4_t z4{0, 0, 0, 0};
    i32x8_t z8{0, 0, 0, 0, 0, 0, 0, 0};

    // Load global → LDS, then store LDS → global (same descriptor, same address)
    __builtin_amdgcn_tensor_load_to_lds(g0, g1, z4, z4, z8, 0);
    __builtin_amdgcn_s_wait_tensorcnt(0);

    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 0);
    __builtin_amdgcn_s_wait_tensorcnt(0);
}
