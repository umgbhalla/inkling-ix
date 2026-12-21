#include <metal_stdlib>
using namespace metal;

kernel void k(device bfloat *out [[buffer(0)]], constant bfloat *in [[buffer(1)]]) {
    bfloat x = in[0];
    bfloat y = bfloat(1.0f);
    out[0] = x + y;
}
