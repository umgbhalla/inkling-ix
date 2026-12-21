#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]], constant float *in [[buffer(1)]]) {
#pragma clang fp contract(off)
    float a = in[0], b = in[1], c = in[2];
    float r = a * b + c;
    out[0] = r + exp(a);
}
