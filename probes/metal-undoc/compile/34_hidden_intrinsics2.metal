#include <metal_stdlib>
using namespace metal;

#pragma METAL internals : enable
kernel void k(device half *out [[buffer(0)]], device half *in [[buffer(1)]]) {
    auto a = __metal_simdgroup_matrix_8x8_load(in, ulong(8), ulong2(0, 0), false,
        __METAL_SIMDGROUP_LOAD_STORE_BOUNDS_CHECK_NONE__);
    auto b = __metal_simdgroup_matrix_8x8_init_filled(half(1.0h));
    auto c = __metal_simdgroup_matrix_8x8_init_diag(half(0.0h));
    auto d = __metal_simdgroup_matrix_8x8_multiply_accumulate(a, b, c, vec<half, 64>());
    __metal_simdgroup_matrix_8x8_store(d, out, ulong(8), ulong2(0, 0), false,
        __METAL_SIMDGROUP_LOAD_STORE_BOUNDS_CHECK_NONE__);
}
#pragma METAL internals : disable
