#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]], constant float *in [[buffer(1)]]) {
    float x = in[0];
    out[0] = metal::precise::exp(x) + metal::precise::rsqrt(x) + metal::precise::sin(x);
}
