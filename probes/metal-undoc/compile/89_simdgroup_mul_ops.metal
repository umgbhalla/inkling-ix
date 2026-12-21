#include <metal_stdlib>
using namespace metal;

kernel void k(device half *out [[buffer(0)]], device half *in [[buffer(1)]]) {
    simdgroup_matrix<half, 8, 8> a;
    simdgroup_matrix<half, 8, 8> b;
    simdgroup_matrix<half, 8, 8> c = a * b;
    simdgroup_matrix<half, 8, 8> d;
    d = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);
    c = c * d;
    c *= d;
    simdgroup_store(c, out, 8, ulong2(0, 0), false);
}
