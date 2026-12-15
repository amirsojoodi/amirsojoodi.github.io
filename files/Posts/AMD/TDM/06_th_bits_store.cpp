// cachepolicy th bits [2:0] on tensor_store_from_lds.
// Compile only, never run:
//   hipcc --offload-arch=gfx1250 -O2 --cuda-device-only -S 06_th_bits_store.cpp -o 06_th_bits_store.s
//   grep -E "tensor|s_wait_tensor" 06_th_bits_store.s

#include <hip/hip_runtime.h>

__global__ void tdm_th_bits_store() {
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    using i32x8_t = int32_t  __attribute__((ext_vector_type(8)));
    using i32x4_t = int32_t  __attribute__((ext_vector_type(4)));

    u32x4_t g0{1u, 0u, 0u, (2u << 30)};
    i32x8_t g1{(1 << 16), (64 << 16), (1 << 16), (64 << 16), 1, 64, 64, 0};
    i32x4_t z4{0, 0, 0, 0};
    i32x8_t z8{0, 0, 0, 0, 0, 0, 0, 0};

    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 0); // th=0: default
    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 1); // th=1: TH_STORE_NT
    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 2); // th=2: TH_STORE_HT
    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 3); // th=3: TH_STORE_WB
    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 4); // th=4: TH_STORE_NT_RT
    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 5); // th=5: TH_STORE_RT_NT
    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 6); // th=6: TH_STORE_NT_HT
    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 7); // th=7: TH_STORE_NT_WB
}
