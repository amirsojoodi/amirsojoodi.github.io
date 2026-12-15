// Minimal tensor_load_to_lds + s_wait_tensorcnt, built from raw vector types.
// Compile only, never run:
//   hipcc --offload-arch=gfx1250 -O2 --cuda-device-only -S 01_minimal_load.cpp -o 01_minimal_load.s
//   grep -E "tensor|s_wait_tensor" 01_minimal_load.s

#include <hip/hip_runtime.h>

__global__ void tdm_minimal_load() {
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    using i32x8_t = int32_t  __attribute__((ext_vector_type(8)));
    using i32x4_t = int32_t  __attribute__((ext_vector_type(4)));

    // GROUP0: control word + LDS addr + global addr
    // SGPR0[1:0]=count=1, SGPR3[31:30]=type=2 (non-gather)
    u32x4_t g0{};
    g0[0] = 1u;           // count=1
    g0[1] = 0u;           // LDS addr = 0
    g0[2] = 0u;           // global addr lo = 0
    g0[3] = (2u << 30);   // type=2, global addr hi = 0

    // GROUP1: tensor layout for a 128-element × 32-row fp16 tile
    // data_size=1 (fp16), tensor_dim0=128, tensor_dim1=32,
    // tile_dim0=128, tile_dim1=32, tile_dim2=0 (2D)
    i32x8_t g1{};
    g1[0] = (1 << 16);       // data_size=1 in bits[17:16]
    g1[1] = (128 << 16);     // tensor_dim0 lo in bits[31:16]
    g1[2] = (32 << 16);      // tensor_dim1 lo in bits[31:16]
    g1[3] = (128 << 16);     // tile_dim0 in bits[31:16]
    g1[4] = 32;              // tile_dim1 in bits[15:0]
    g1[5] = 128;             // stride_dim0 lo
    g1[6] = (4096 << 16);   // stride_dim1 lo (128*32)
    g1[7] = 0;

    // Unused groups — compiler drops these when all zero
    i32x4_t z4{0, 0, 0, 0};
    i32x8_t z8{0, 0, 0, 0, 0, 0, 0, 0};

    __builtin_amdgcn_tensor_load_to_lds(g0, g1, z4, z4, z8, 0);
    __builtin_amdgcn_s_wait_tensorcnt(0);
}
