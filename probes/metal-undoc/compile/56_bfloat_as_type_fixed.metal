#include <metal_stdlib>
using namespace metal;

kernel void k(device bfloat *out [[buffer(0)]], constant bfloat *in [[buffer(1)]]) {
    bfloat x = in[0];
    out[0] = as_type<bfloat>(ushort(0x3F80));
    out[1] = bfloat(as_type<ushort>(x));
    out[2] = bfloat(float(x) * 2.0f + 1.0f);
}
