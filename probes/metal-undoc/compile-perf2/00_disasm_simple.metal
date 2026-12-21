#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    float x = float(tid);
    out[tid] = x * 2.0f + 1.0f;
}
