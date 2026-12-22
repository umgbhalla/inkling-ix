#include <metal_stdlib>
using namespace metal;

// Refmath Q1 and pre-rounding dot in Q3/Q6. Each lane carries two independent
// columns. Table entries are float32(scale * float32(amax / denominator)).
kernel void expert_pair(device const uchar *codes [[buffer(0)]],
                        device const uchar *scales [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant uint &cols [[buffer(3)]],
                        device const float2 *x [[buffer(4)]],
                        device const float *table [[buffer(5)]],
                        device const float2 *pairs [[buffer(6)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_position_in_threadgroup]]) {
    uint expert = row / 2304;
    uint pairsPerRow = cols / 2;
    device const float *factor = table + expert * 256;
    device const float2 *input = x + expert * pairsPerRow;
    float2 acc = 0;
    #pragma clang loop unroll_count(6)
    for (uint i = lane; i < pairsPerRow; i += 32) {
        uint pos = row * pairsPerRow + i;
        float2 weight = pairs[codes[pos]] * factor[scales[pos / 8]];
        acc += input[i] * weight;
    }
    threadgroup float2 partial[32];
    partial[lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float sum = 0;
        for (uint i = 0; i < 32; i++) {
            sum += partial[i].x;
            sum += partial[i].y;
        }
        out[row] = sum;
    }
}

// Eight consecutive weights per lane, four rows per SIMD group.
kernel void expert_eight(device const uchar4 *codes [[buffer(0)]],
                         device const uchar *scales [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         constant uint &cols [[buffer(3)]],
                         device const float4 *x [[buffer(4)]],
                         device const float *table [[buffer(5)]],
                         device const half2 *pairs [[buffer(6)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]]) {
    uint row = group * 4 + tid / 8;
    uint lane = tid % 8;
    uint expert = row / 2304;
    device const float *factor = table + expert * 256;
    device const float4 *input = x + expert * (cols / 4);
    float4 a = 0, b = 0;
    #pragma clang loop unroll_count(3)
    for (uint i = lane; i < cols / 8; i += 8) {
        uint pos = row * (cols / 8) + i;
        uchar4 c = codes[pos];
        float scale = factor[scales[pos / 2]];
        float4 w0 = float4(half4(pairs[c.x], pairs[c.y])) * scale;
        float4 w1 = float4(half4(pairs[c.z], pairs[c.w])) * scale;
        a += input[i * 2] * w0;
        b += input[i * 2 + 1] * w1;
    }
    threadgroup float4 partial[64];
    partial[tid * 2] = a;
    partial[tid * 2 + 1] = b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        float sum = 0;
        for (uint i = 0; i < 16; i++) {
            float4 t = partial[tid * 2 + i];
            sum += t.x;
            sum += t.y;
            sum += t.z;
            sum += t.w;
        }
        out[row] = sum;
    }
}
