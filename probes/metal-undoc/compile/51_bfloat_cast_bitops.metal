#include <metal_stdlib>
using namespace metal;

kernel void k(device bfloat *out [[buffer(0)]], constant bfloat *in [[buffer(1)]]) {
    bfloat x = in[0];
    out[0] = bfloat(float(x) * 2.0f + 1.0f);
    out[1] = as_type<bfloat>(as_type<ushort>(x) & ushort(0x7FFF));
}
