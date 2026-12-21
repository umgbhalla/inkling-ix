#include <metal_stdlib>
using namespace metal;

kernel void k(device int *out [[buffer(0)]], constant int *in [[buffer(1)]]) {
    simdgroup_matrix<int, 8, 8> a = make_filled_simdgroup_matrix<int, 8, 8>(1);
    simdgroup_store(a, out, 8, ulong2(0, 0), false);
}
