#include <metal_stdlib>
using namespace metal;

kernel void k(device bfloat *out [[buffer(0)]], constant bfloat *in [[buffer(1)]]) {
    bfloat2 v = bfloat2(in[0], in[1]);
    bfloat2 w = v + bfloat2(bfloat(1.0f), bfloat(1.0f));
    out[0] = w[0];
    out[1] = w[1];
}
