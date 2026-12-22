// Lane C: same-bit pair_norm + controller down_weight gemv fusion probe.
#include "common.h"
struct CNormArgs { uint rows, cols, round; };
kernel void pair_norm_ref(device const float *d [[buffer(0)]], device const float *m [[buffer(1)]],
                          device float *n [[buffer(2)]], uint tid [[thread_position_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 part[8];
    float dv[9], mv[9];
    float2 s = 0;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 9; k++) { uint c = tid + k * 256; float a = d[c], b = m[c]; dv[k] = a; mv[k] = b; s += float2(a*a, b*b); }
    s = simd_sum(s); if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0; for (uint i = 0; i < 8; i++) s += part[i];
    float2 r = 1.0f / sqrt(s / H + EPS);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 9; k++) { uint c = tid + k * 256; n[c] = bf(dv[k] * r.x); n[H + c] = bf(mv[k] * r.y); }
}
struct GArgs { uint cols, round; };
kernel void gemv_ref(device const ushort4 *W [[buffer(0)]], device const float4 *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant GArgs &a [[buffer(3)]],
                     uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
    uint lane = tid % 16, row = group * 2 + tid / 16;
    threadgroup float part[32];
    device const ushort4 *w = W + ulong(row) * (a.cols / 4) + lane * 4;
    device const float4 *xp = x + lane * 4;
    float s = 0;
    for (uint b = 0; b < a.cols / 4; b += 64)
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) s = chain(s, xp[b + i], widen(w[b + i]));
    part[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float ss = 0;
        for (uint i = 0; i < 16; i++) ss += part[tid + i];
        y[row] = a.round ? bf(ss) : ss;
    }
}
kernel void pair_down_fused(device const float *d [[buffer(0)]], device const float *m [[buffer(1)]],
                            device const ushort4 *W [[buffer(2)]], device float *y [[buffer(3)]],
                            constant GArgs &a [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float pair[2 * H];
    threadgroup float2 part[8];
    threadgroup float partG[32][32];
    float dv[9], mv[9];
    if (tid < 256) {
        float2 s = 0;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 9; k++) { uint c = tid + k * 256; float aa = d[c], bb = m[c]; dv[k] = aa; mv[k] = bb; s += float2(aa*aa, bb*bb); }
        s = simd_sum(s); if (simd_is_first()) part[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
        float2 s = 0; for (uint i = 0; i < 8; i++) s += part[i];
        float2 r = 1.0f / sqrt(s / H + EPS);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 9; k++) {
            uint c = tid + k * 256;
            pair[c] = bf(dv[k] * r.x);
            pair[H + c] = bf(mv[k] * r.y);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint warp = tid / 32, lane16 = lane % 16, row = warp * 2 + lane / 16;
    device const ushort4 *w = W + ulong(row) * (a.cols / 4) + lane16 * 4;
    threadgroup const float4 *xp = (threadgroup const float4 *)pair + lane16 * 4;
    float s = 0;
    for (uint b = 0; b < a.cols / 4; b += 64)
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) s = chain(s, xp[b + i], widen(w[b + i]));
    partG[warp][lane] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0 || lane == 16) {
        float ss = 0;
        for (uint i = 0; i < 16; i++) ss += partG[warp][lane + i];
        y[row] = a.round ? bf(ss) : ss;
    }
}
