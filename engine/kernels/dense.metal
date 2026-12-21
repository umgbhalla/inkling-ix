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

// gemv for a chunk of tokens, in tiles of GEMM_ROWS rows by GEMM_TOKENS tokens. Weights are read once per tile column.
// Every output keeps gemv's 64 partial sums and their final order, so the bits are gemv's.
// A tile past the last token repeats it and drops the result.
constant uint GEMM_ROWS = 4, GEMM_TOKENS = 4;  // Engine.gemmRows, gemmTokens
struct GemmArgs { uint cols, round, stride, tokens; };
kernel void gemm(device const ushort2 *W [[buffer(0)]], device const float *x [[buffer(1)]],
                 device float *y [[buffer(2)]], constant GemmArgs &a [[buffer(3)]],
                 uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint nb = a.cols / 64, row = tile.x * GEMM_ROWS;
    device const ushort2 *w = W + ulong(row) * nb * 32 + lane;
    device const float2 *in[GEMM_TOKENS];
    float2 acc[GEMM_ROWS][GEMM_TOKENS];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < GEMM_TOKENS; t++) {
        in[t] = (device const float2 *)(x + min(tile.y * GEMM_TOKENS + t, a.tokens - 1) * a.stride) + lane;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < GEMM_ROWS; r++) acc[r][t] = 0;
    }
    for (uint b = 0; b < nb; b++) {
        float2 u[GEMM_TOKENS];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < GEMM_TOKENS; t++) u[t] = in[t][b * 32];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < GEMM_ROWS; r++) {
            float2 v = as_type<float2>(uint2(w[(r * nb + b) * 32]) << 16);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < GEMM_TOKENS; t++) acc[r][t] += v * u[t];
        }
    }
    threadgroup float2 part[GEMM_ROWS * GEMM_TOKENS][32];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < GEMM_ROWS * GEMM_TOKENS; i++) part[i][lane] = acc[i / GEMM_TOKENS][i % GEMM_TOKENS];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t = tile.y * GEMM_TOKENS + lane % GEMM_TOKENS;
    if (lane < GEMM_ROWS * GEMM_TOKENS && t < a.tokens) {
        float s = 0;
        for (uint i = 0; i < 32; i++) { s += part[lane][i].x; s += part[lane][i].y; }
        y[t * a.stride + row + lane / GEMM_TOKENS] = a.round ? bf(s) : s;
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
