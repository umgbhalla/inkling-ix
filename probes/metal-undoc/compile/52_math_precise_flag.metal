#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]], constant float *in [[buffer(1)]]) {
    float x = in[0];
    float e = exp(x);
    float r = rsqrt(x);
    float s = sin(x);
    out[0] = e + r + s;
}
