#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]], constant float *in [[buffer(1)]]) {
    float8 a = float8(1.0f);
    out[0] = a[0];
}
