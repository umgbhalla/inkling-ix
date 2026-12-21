// Dense bf16 matrix-vector product and the output argmax.
#include "common.h"

// One row per threadgroup, two columns per lane, fixed sum order (ix-astra's paired kernel).
struct GemvArgs { uint cols, round; };
kernel void gemv(device const ushort2 *W [[buffer(0)]], device const float2 *x [[buffer(1)]],
                 device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                 uint row [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
    float2 acc = 0;
    uint nb = a.cols / 64;
    device const ushort2 *w = W + ulong(row) * nb * 32;
    #pragma clang loop unroll_count(12)
    for (uint b = 0; b < nb; b++)
        acc += as_type<float2>(uint2(w[b * 32 + lane]) << 16) * x[b * 32 + lane];
    threadgroup float2 part[32];
    part[lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float s = 0;
        for (uint i = 0; i < 32; i++) { s += part[i].x; s += part[i].y; }
        y[row] = a.round ? bf(s) : s;
    }
}

// gemv for a chunk of tokens, in tiles of 4 rows by 4 tokens. Weights are read once per tile column.
// Every output keeps gemv's 64 partial sums and their final order, so the bits are gemv's.
// A tile past the last token repeats it and drops the result.
struct GemmArgs { uint cols, round, stride, tokens; };
kernel void gemm(device const ushort2 *W [[buffer(0)]], device const float *x [[buffer(1)]],
                 device float *y [[buffer(2)]], constant GemmArgs &a [[buffer(3)]],
                 uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint nb = a.cols / 64, row = tile.x * 4;
    device const ushort2 *w[4];
    device const float2 *in[4];
    float2 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++) {
        w[i] = W + ulong(row + i) * nb * 32 + lane;
        in[i] = (device const float2 *)(x + min(tile.y * 4 + i, a.tokens - 1) * a.stride) + lane;
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 4; t++) acc[i][t] = 0;
    }
    for (uint b = 0; b < nb * 32; b += 32) {
        float2 v[4], u[4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) { v[i] = as_type<float2>(uint2(w[i][b]) << 16); u[i] = in[i][b]; }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++)
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 4; t++) acc[i][t] += v[i] * u[t];
    }
    threadgroup float2 part[16][32];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i++) part[i][lane] = acc[i / 4][i % 4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t = tile.y * 4 + lane % 4;
    if (lane < 16 && t < a.tokens) {
        float s = 0;
        for (uint i = 0; i < 32; i++) { s += part[lane][i].x; s += part[lane][i].y; }
        y[t * a.stride + row + lane / 4] = a.round ? bf(s) : s;
    }
}

// Greedy pick, two steps. Ties go to the lower id. The final softcap is monotone, so it is skipped.
kernel void argmax_part(device const float *logits [[buffer(0)]], device float2 *part [[buffer(1)]],
                        constant uint &n [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                        uint lane [[thread_position_in_threadgroup]]) {
    float best = -INFINITY;
    uint id = 0xFFFFFFFF;
    for (uint i = g * 1024 + lane; i < min(n, (g + 1) * 1024); i += 32)
        if (logits[i] > best) { best = logits[i]; id = i; }
    float top = simd_max(best);
    id = simd_min(best == top ? id : 0xFFFFFFFF);
    if (lane == 0) part[g] = float2(top, as_type<float>(id));
}
kernel void argmax_final(device const float2 *part [[buffer(0)]], device uint *token [[buffer(1)]],
                         device uint *log [[buffer(2)]], constant uint2 &a [[buffer(3)]],
                         uint tid [[thread_position_in_grid]]) {
    float best = -INFINITY;
    uint id = 0;
    for (uint g = 0; g < a.x; g++)
        if (part[g].x > best) { best = part[g].x; id = as_type<uint>(part[g].y); }
    token[0] = id;
    log[a.y] = id;
}
