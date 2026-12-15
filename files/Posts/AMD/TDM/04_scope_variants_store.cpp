// cachepolicy scope bits [4:3] on tensor_store_from_lds.
// Compile only, never run:
//   hipcc --offload-arch=gfx1250 -O2 --cuda-device-only -S 04_scope_variants_store.cpp -o 04_scope_variants_store.s
//   grep -E "tensor|s_wait_tensor" 04_scope_variants_store.s

#include <hip/hip_runtime.h>

__global__ void tdm_scope_variants_store() {
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    using i32x8_t = int32_t  __attribute__((ext_vector_type(8)));
    using i32x4_t = int32_t  __attribute__((ext_vector_type(4)));

    u32x4_t g0{1u, 0u, 0u, (2u << 30)};
    i32x8_t g1{(1 << 16), (64 << 16), (1 << 16), (64 << 16), 1, 64, 64, 0};
    i32x4_t z4{0, 0, 0, 0};
    i32x8_t z8{0, 0, 0, 0, 0, 0, 0, 0};

    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 0);  // SCOPE_WGP (default)
    __builtin_amdgcn_s_wait_tensorcnt(0);

    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 8);  // SCOPE_SE
    __builtin_amdgcn_s_wait_tensorcnt(0);

    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 16); // SCOPE_DEV
    __builtin_amdgcn_s_wait_tensorcnt(0);

    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 24); // SCOPE_SYS
    __builtin_amdgcn_s_wait_tensorcnt(0);

    __builtin_amdgcn_tensor_store_from_lds(g0, g1, z4, z4, z8, 25); // TH_STORE_NT | SCOPE_SYS
    __builtin_amdgcn_s_wait_tensorcnt(0);
}
