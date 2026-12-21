#include <metal_stdlib>
using namespace metal;

kernel void k(device half *out [[buffer(0)]], constant half *in [[buffer(1)]]) {
    float4x4 a = float4x4(1.0f);
    float4x4 b = float4x4(2.0f);
    float4x4 c = a * b;
    out[0] = half(c[0][0]);
}
