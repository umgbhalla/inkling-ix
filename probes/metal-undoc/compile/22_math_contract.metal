#include <metal_stdlib>
using namespace metal;

kernel void k(device half *out [[buffer(0)]], constant half *in [[buffer(1)]]) {
    float a = float(in[0]);
    float b = float(in[1]);
    float c = float(in[2]);
    float r = a * b + c;
    out[0] = half(r);
}
