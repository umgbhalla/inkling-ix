#include <metal_stdlib>
using namespace metal;

// Scalar function constant used in arithmetic (specialized at pipeline creation).
constant float SCALE_FC [[function_constant(0)]];
constant int COUNT_FC [[function_constant(1)]];

kernel void fc_scalar(device float *out [[buffer(0)]],
                      constant float *in [[buffer(1)]],
                      uint tid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    for (int i = 0; i < COUNT_FC; ++i) {
        acc += in[tid + i];
    }
    out[tid] = acc * SCALE_FC;
}
