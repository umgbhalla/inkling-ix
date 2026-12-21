#include <metal_stdlib>
using namespace metal;

kernel void k(device bfloat *out [[buffer(0)]], constant bfloat *in [[buffer(1)]]) {
    simdgroup_bfloat8x8 a = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(1.0f));
    simdgroup_bfloat8x8 b = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(1.0f));
    simdgroup_bfloat8x8 c = simdgroup_bfloat8x8(bfloat(0.0f));
    simdgroup_multiply_accumulate(c, a, b, c);
    simdgroup_store(c, out, 8, ulong2(0, 0), false);
}
