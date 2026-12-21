#include <metal_stdlib>
using namespace metal;

kernel void k(device bfloat *out [[buffer(0)]], constant bfloat *in [[buffer(1)]]) {
    bfloat16 v = bfloat16(0.0f);
    out[0] = v[0];
}
