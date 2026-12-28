// Small real kernels for the engine-like chain probe:
// rms_norm, pair_norm, route, a 20 MB streaming read, and a single-pipeline
// selector kernel for the rms_norm/pair_norm remedy.
#include <metal_stdlib>
using namespace metal;

constant uint H = 2304;
constant float EPS = 1e-6f;
inline float widen(ushort b) { return as_type<float>(uint(b) << 16); }
inline ushort bf_bits(float x) {
    uint u = as_type<uint>(x);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf(float x) { return widen(bf_bits(x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

inline void rms_norm_row(device const float *x, device const ushort *w, device float *y,
                         uint tid, uint sg, threadgroup float *part) {
    float xv[9], wv[9];
    float s = 0;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 9; k++) {
        uint c = tid + k * 256;
        float v = x[c];
        xv[k] = v;
        wv[k] = widen(w[c]);
        s = fma(v, v, s);
    }
    s = simd_sum(s);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint i = 0; i < 8; i++) s += part[i];
    float r = 1.0f / sqrt(s / H + EPS);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 9; k++) y[tid + k * 256] = bf(xv[k] * r * wv[k]);
}
kernel void chain_rms_norm(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                           device float *y [[buffer(2)]], uint tid [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    rms_norm_row(x, w, y, tid, sg, part);
}

inline void pair_norm_row(device const float *d, device const float *m, device float *n,
                          uint tid, uint sg, threadgroup float2 *part) {
    float dv[9], mv[9];
    float2 s = 0;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 9; k++) {
        uint c = tid + k * 256;
        float a = d[c], b = m[c];
        dv[k] = a; mv[k] = b;
        s += float2(a * a, b * b);
    }
    s = simd_sum(s);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint i = 0; i < 8; i++) s += part[i];
    float2 r = 1.0f / sqrt(s / H + EPS);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 9; k++) {
        uint c = tid + k * 256;
        n[c] = bf(dv[k] * r.x);
        n[H + c] = bf(mv[k] * r.y);
    }
}
kernel void chain_pair_norm(device const float *d [[buffer(0)]], device const float *m [[buffer(1)]],
                            device float *n [[buffer(2)]], uint tid [[thread_position_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 part[8];
    pair_norm_row(d, m, n, tid, sg, part);
}

inline void route_row(device const float *zeta, device const float *bias,
                      device uint *ids, device float *gamma, uint lane) {
    float p[4], score[4];
    for (uint j = 0; j < 4; j++) {
        uint e = j * 32 + lane;
        p[j] = sigmoid(zeta[e]);
        score[j] = p[j] + bias[e];
    }
    float g = 0, total = 0;
    for (uint k = 0; k < 8; k++) {
        float top = -INFINITY;
        uint arg = 0;
        for (uint j = 0; j < 4; j++)
            if (score[j] > top) { top = score[j]; arg = j; }
        float best = simd_max(top);
        uint winner = simd_min(top == best ? arg * 32 + lane : 128u);
        float value = simd_shuffle(p[arg], ushort(winner % 32));
        if (lane == winner % 32) score[arg] = -INFINITY;
        if (lane == k) { ids[k] = winner; g = value; }
        total += value;
    }
    if (lane < 8) gamma[lane] = 8.0f * g / total;
}
kernel void chain_route(device const float *zeta [[buffer(0)]], device const float *bias [[buffer(1)]],
                        device uint *ids [[buffer(2)]], device float *gamma [[buffer(3)]],
                        uint lane [[thread_index_in_simdgroup]]) {
    route_row(zeta, bias, ids, gamma, lane);
}

// Streams exactly 20 MiB from device memory; one output per participating thread.
constant uint HEAVY_FLOAT4 = 20u * 1024u * 1024u / 16u;
kernel void heavy_read(device const float4 *in [[buffer(0)]], device float *out [[buffer(1)]],
                       uint gid [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    float s = 0;
    for (uint i = gid; i < HEAVY_FLOAT4; i += n) {
        float4 v = in[i];
        s += v.x + v.y + v.z + v.w;
    }
    out[gid] = s;
}

// One pipeline for two same-shape small kernels, selected by a constant value.
kernel void small_switch(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                         device float *y [[buffer(2)]], device const float *d [[buffer(3)]],
                         device const float *m [[buffer(4)]], device float *n [[buffer(5)]],
                         constant uint &which [[buffer(6)]], uint tid [[thread_position_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    threadgroup float2 part2[8];
    if (which == 0) {
        rms_norm_row(x, w, y, tid, sg, part);
    } else {
        pair_norm_row(d, m, n, tid, sg, part2);
    }
}
