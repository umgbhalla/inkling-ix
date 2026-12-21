#include <metal_stdlib>
using namespace metal;

kernel void k(device half *out [[buffer(0)]], constant half *in [[buffer(1)]]) {
    simdgroup_matrix<half, 16, 16> a = make_filled_simdgroup_matrix<half, 16, 16>(1.0h);
    simdgroup_store(a, out, 16, ulong2(0, 0), false);
}
