#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]]) {
    simdgroup_matrix<float, 8, 8> d = simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<half, 8, 8> a = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);
    simdgroup_matrix<half, 8, 8> b = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);
    simdgroup_matrix<half, 8, 8> c = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_multiply_accumulate(d, a, b, c);
    simdgroup_store(d, out, 8, ulong2(0, 0), false);
}
