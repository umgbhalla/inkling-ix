#include <metal_stdlib>
using namespace metal;

kernel void k(device half *out [[buffer(0)]], constant half *in [[buffer(1)]]) {
    simdgroup_matrix<half, 8, 8> a;
    simdgroup_matrix<half, 8, 8> b;
    simdgroup_matrix<half, 8, 8> c = simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_matrix<half, 8, 8> d = simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_load(a, in, 8);
    simdgroup_load(b, in, 8);
    simdgroup_multiply_accumulate(d, a, b, c);
    simdgroup_store(d, out, 8);
}
