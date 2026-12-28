// Paired probe: old vs load-first quant_nvfp4/quant_mxfp8 activation kernels,
// plus the real dense gemv used for the router product (gate.weight).
#include <metal_stdlib>
using namespace metal;

constant uint H = 2304;
inline float widen(ushort b) { return as_type<float>(uint(b) << 16); }
inline float4 widen(ushort4 b) { return as_type<float4>(uint4(b) << 16); }
inline ushort bf_bits(float x) {
    uint u = as_type<uint>(x);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf(float x) { return widen(bf_bits(x)); }
#define UNROLL _Pragma("clang loop unroll(full)")
inline float chain(float s, float4 x, float4 w) {
    s = fma(x.x, w.x, s);
    s = fma(x.y, w.y, s);
    s = fma(x.z, w.z, s);
    return fma(x.w, w.w, s);
}
inline float dense_chain(device const ushort4 *w, device const float4 *x, uint cols) {
    float s = 0;
    for (uint b = 0; b < cols / 4; b += 64)
        UNROLL for (uint i = 0; i < 4; i++) s = chain(s, x[b + i], widen(w[b + i]));
    return s;
}

// ---- exact arithmetic helpers copied from engine/kernels/moe.metal ----
inline float e4m3(float x) {
    int ex;
    float a = abs(x);
    frexp(a, ex);
    float step = ldexp(1.0f, max(ex - 1, -6) - 3);
    return copysign(min(rint(a / step) * step, 448.0f), x);
}
inline float scaled_e2m1(float v, float s) {
    float a = abs(v);
    float low = a < 0.75f * s ? (a > 0.25f * s ? 0.5f : 0.0f)
                              : (a > 1.25f * s ? 1.5f : 1.0f);
    float high = a < 3.5f * s ? (a > 2.5f * s ? 3.0f : 2.0f)
                             : (a > 5.0f * s ? 6.0f : 4.0f);
    return s > 0 ? copysign((a < 1.75f * s ? low : high) * s, v) : 0.0f;
}

inline void quant_nvfp4_row_old(device const float *x, device float *y,
                            uint row, uint b, uint blocks, uint lane, uint group, uint groups,
                            threadgroup float *peaks) {
    device const float *in = x + (row * blocks + b) * 16;
    float peak = 0;
    for (uint i = 0; i < 16; i++) peak = max(peak, abs(in[i]));
    float groupPeak = simd_max(peak);
    if (lane == 0) peaks[group] = groupPeak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = simd_max(lane < groups ? peaks[lane] : 0.0f);
    float enc = amax > 0 ? 1536.0f / amax : 0.0f;
    float s6 = e4m3(min(peak * enc / 6.0f, 448.0f)), s4 = e4m3(min(peak * enc / 4.0f, 448.0f));
    float q6[16], q4[16], err6 = 0, err4 = 0;
    for (uint i = 0; i < 16; i++) {
        float v = in[i] * enc;
        q6[i] = scaled_e2m1(v, s6);
        q4[i] = scaled_e2m1(v, s4);
        err6 += abs(q6[i] - v);
        err4 += abs(q4[i] - v);
    }
    for (uint i = 0; i < 16; i++) y[(row * blocks + b) * 16 + i] = (err4 < err6 ? q4[i] : q6[i]) * (amax / 1536.0f);
}
kernel void quant_nvfp4_old(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        uint row [[threadgroup_position_in_grid]], uint b [[thread_position_in_threadgroup]],
                        uint blocks [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint group [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float peaks[5];
    quant_nvfp4_row_old(x, y, row, b, blocks, lane, group, groups, peaks);
}

inline void quant_nvfp4_row_new(device const float *x, device float *y,
                            uint row, uint b, uint blocks, uint lane, uint group, uint groups,
                            threadgroup float *peaks) {
    device const float *in = x + (row * blocks + b) * 16;
    device const float4 *in4 = (device const float4 *)in;
    float4 v0 = in4[0], v1 = in4[1], v2 = in4[2], v3 = in4[3];
    float xv[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                    v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
    float peak = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i++) peak = max(peak, abs(xv[i]));
    float groupPeak = simd_max(peak);
    if (lane == 0) peaks[group] = groupPeak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = simd_max(lane < groups ? peaks[lane] : 0.0f);
    float enc = amax > 0 ? 1536.0f / amax : 0.0f;
    float s6 = e4m3(min(peak * enc / 6.0f, 448.0f)), s4 = e4m3(min(peak * enc / 4.0f, 448.0f));
    float q6[16], q4[16], err6 = 0, err4 = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i++) {
        float v = xv[i] * enc;
        q6[i] = scaled_e2m1(v, s6);
        q4[i] = scaled_e2m1(v, s4);
        err6 += abs(q6[i] - v);
        err4 += abs(q4[i] - v);
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i++) y[(row * blocks + b) * 16 + i] = (err4 < err6 ? q4[i] : q6[i]) * (amax / 1536.0f);
}
kernel void quant_nvfp4_new(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        uint row [[threadgroup_position_in_grid]], uint b [[thread_position_in_threadgroup]],
                        uint blocks [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint group [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float peaks[5];
    quant_nvfp4_row_new(x, y, row, b, blocks, lane, group, groups, peaks);
}

inline void quant_mxfp8_row_old(device const float *x, device float *y, uint b) {
    float peak = 0;
    for (uint i = 0; i < 32; i++) peak = max(peak, abs(x[b * 32 + i]));
    int ex;
    float m = frexp(peak / 448.0f, ex);
    int k = clamp(m > 0.5f ? ex : ex - 1, -127, 127);
    for (uint i = 0; i < 32; i++) y[b * 32 + i] = ldexp(e4m3(ldexp(x[b * 32 + i], -k)), k);
}
kernel void quant_mxfp8_old(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        uint b [[thread_position_in_grid]]) {
    quant_mxfp8_row_old(x, y, b);
}

inline void quant_mxfp8_row_new(device const float *x, device float *y, uint b) {
    device const float4 *in4 = (device const float4 *)(x + b * 32);
    float4 v0 = in4[0], v1 = in4[1], v2 = in4[2], v3 = in4[3];
    float4 v4 = in4[4], v5 = in4[5], v6 = in4[6], v7 = in4[7];
    float xv[32] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                    v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
                    v4.x, v4.y, v4.z, v4.w, v5.x, v5.y, v5.z, v5.w,
                    v6.x, v6.y, v6.z, v6.w, v7.x, v7.y, v7.z, v7.w};
    float peak = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32; i++) peak = max(peak, abs(xv[i]));
    int ex;
    float m = frexp(peak / 448.0f, ex);
    int k = clamp(m > 0.5f ? ex : ex - 1, -127, 127);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32; i++) y[b * 32 + i] = ldexp(e4m3(ldexp(xv[i], -k)), k);
}
kernel void quant_mxfp8_new(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        uint b [[thread_position_in_grid]]) {
    quant_mxfp8_row_new(x, y, b);
}

// ---- real dense gemv, copied from engine/kernels/dense.metal ----
struct GemvArgs { uint cols, round; };
kernel void gemv_router(device const ushort4 *W [[buffer(0)]], device const float4 *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                        uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
    uint lane = tid % 16, row = group * 2 + tid / 16;
    threadgroup float part[32];
    part[tid] = dense_chain(W + ulong(row) * (a.cols / 4) + lane * 4, x + lane * 4, a.cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float s = 0;
        for (uint i = 0; i < 16; i++) s += part[tid + i];
        y[row] = a.round ? bf(s) : s;
    }
}
