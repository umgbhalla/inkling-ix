#include <metal_stdlib>
using namespace metal;
// A light stage: every thread rewrites its own values from the stage before.
kernel void light(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    y[i] = x[i] + 1.0f;
}
kernel void warm(device const float4 *x [[buffer(0)]], device float *y [[buffer(1)]], uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    float s = 0;
    for (uint k = i; k < 4194304u; k += n) { float4 v = x[k]; s += v.x + v.y + v.z + v.w; }
    y[i] = s;
}
