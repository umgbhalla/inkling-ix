#include <metal_stdlib>
using namespace metal;

#pragma METAL internals : enable
kernel void k(device half *out [[buffer(0)]], device half *in [[buffer(1)]]) {
    auto a = __metal_simdgroup_matrix_8x8_load(in, ulong(8), ulong2(0, 0), false,
        __METAL_SIMDGROUP_LOAD_STORE_BOUNDS_CHECK_BOTH__);
    __metal_simdgroup_matrix_8x8_store(a, out, ulong(8), ulong2(0, 0), false,
        __METAL_SIMDGROUP_LOAD_STORE_BOUNDS_CHECK_BOTH__);
}
#pragma METAL internals : disable
