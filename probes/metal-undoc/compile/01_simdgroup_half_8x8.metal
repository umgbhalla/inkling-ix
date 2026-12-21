#include <metal_stdlib>
using namespace metal;

kernel void k(device half *out [[buffer(0)]], constant half *in [[buffer(1)]]) {
    simdgroup_matrix<half, 8, 8> a = simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_matrix<half, 8, 8> b = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);
    simdgroup_multiply_accumulate(a, b, b, a);
    simdgroup_store(a, out, 8, ulong2(0, 0), false);
}
