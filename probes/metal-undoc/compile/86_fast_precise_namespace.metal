#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]], constant float *in [[buffer(1)]]) {
    float x = in[0];
    float e = metal::fast::exp(x);
    float pe = metal::precise::exp(x);
    out[0] = e;
    out[1] = pe;
}
