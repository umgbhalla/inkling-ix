// Lane A: attention_chunk_compact variants, timing-only removals (wrong results allowed).
// Generated from engine/kernels/attention.metal attention_chunk body; baseline attn_base is Pitch=8.
#include "common.h"

struct AttnChunkArgs { uint pos, stride, cap, window; };

// ---- attn_base ----
kernel void attn_base(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *sink [[buffer(4)]],
                            device const float4 *gate [[buffer(5)]],
                            device float *score [[buffer(6)]],
                            device float4 *out [[buffer(7)]],
                            constant AttnChunkArgs &a [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = group % 8;
    if (g >= 8) return;
    uint t = group / 8, off = t * a.stride;
    uint pos = a.pos + t;
    uint first = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    bool dyn = a.window == 0;
    uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    threadgroup float tops[3][8], zs[3][8];
    threadgroup float4 accs[3][8][32];
    device const float4 *qp = q + off / 4;
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv0 = qp[h0 * 32 + lane], qv1 = qp[h1 * 32 + lane], qv2 = qp[h2 * 32 + lane];
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = first + sg;
        #pragma clang loop unroll_count(6)
        for (; j + 1024 <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
        #pragma clang loop unroll_count(6)
        for (; j <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) {
        top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
    }
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(j * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
        }
    }
    if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
    accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *skp = sink + off;
    device const float4 *gp = gate + off / 4;
    device float4 *op = out + off / 4;
#define FINAL_HEAD(M, HH, ZT, AT) \
    { \
        float zz = 0; float4 aa = 0; \
        for (uint i = 0; i < 8; i++) { zz += zs[M][i]; aa += accs[M][i][lane]; } \
        float open = sigmoid(ZT + log(zz) - skp[HH]); \
        float4 gg = gp[HH * 32 + lane], oo = aa / zz * open; \
        op[HH * 32 + lane] = float4(bf(oo.x * sigmoid(gg.x)), bf(oo.y * sigmoid(gg.y)), \
                                    bf(oo.z * sigmoid(gg.z)), bf(oo.w * sigmoid(gg.w))); \
    }
    FINAL_HEAD(0, h0, top0, acc0)
    FINAL_HEAD(1, h1, top1, acc1)
    FINAL_HEAD(2, h2, top2, acc2)
#undef FINAL_HEAD
}


// ---- attn_noexp ----
kernel void attn_noexp(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *sink [[buffer(4)]],
                            device const float4 *gate [[buffer(5)]],
                            device float *score [[buffer(6)]],
                            device float4 *out [[buffer(7)]],
                            constant AttnChunkArgs &a [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = group % 8;
    if (g >= 8) return;
    uint t = group / 8, off = t * a.stride;
    uint pos = a.pos + t;
    uint first = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    bool dyn = a.window == 0;
    uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    threadgroup float tops[3][8], zs[3][8];
    threadgroup float4 accs[3][8][32];
    device const float4 *qp = q + off / 4;
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv0 = qp[h0 * 32 + lane], qv1 = qp[h1 * 32 + lane], qv2 = qp[h2 * 32 + lane];
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = first + sg;
        #pragma clang loop unroll_count(6)
        for (; j + 1024 <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
        #pragma clang loop unroll_count(6)
        for (; j <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) {
        top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
    }
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = sp[h0 * a.cap + (j - first)] - top0;
            float e1 = sp[h1 * a.cap + (j - first)] - top1;
            float e2 = sp[h2 * a.cap + (j - first)] - top2;
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(j * 8 + kv) * 32 + lane]);
            float e0 = sp[h0 * a.cap + (j - first)] - top0;
            float e1 = sp[h1 * a.cap + (j - first)] - top1;
            float e2 = sp[h2 * a.cap + (j - first)] - top2;
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
        }
    }
    if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
    accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *skp = sink + off;
    device const float4 *gp = gate + off / 4;
    device float4 *op = out + off / 4;
#define FINAL_HEAD(M, HH, ZT, AT) \
    { \
        float zz = 0; float4 aa = 0; \
        for (uint i = 0; i < 8; i++) { zz += zs[M][i]; aa += accs[M][i][lane]; } \
        float open = sigmoid(ZT + log(zz) - skp[HH]); \
        float4 gg = gp[HH * 32 + lane], oo = aa / zz * open; \
        op[HH * 32 + lane] = float4(bf(oo.x * sigmoid(gg.x)), bf(oo.y * sigmoid(gg.y)), \
                                    bf(oo.z * sigmoid(gg.z)), bf(oo.w * sigmoid(gg.w))); \
    }
    FINAL_HEAD(0, h0, top0, acc0)
    FINAL_HEAD(1, h1, top1, acc1)
    FINAL_HEAD(2, h2, top2, acc2)
#undef FINAL_HEAD
}


// ---- attn_noscore ----
kernel void attn_noscore(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *sink [[buffer(4)]],
                            device const float4 *gate [[buffer(5)]],
                            device float *score [[buffer(6)]],
                            device float4 *out [[buffer(7)]],
                            constant AttnChunkArgs &a [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = group % 8;
    if (g >= 8) return;
    uint t = group / 8, off = t * a.stride;
    uint pos = a.pos + t;
    uint first = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    bool dyn = a.window == 0;
    uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    threadgroup float tops[3][8], zs[3][8];
    threadgroup float4 accs[3][8][32];
    device const float4 *qp = q + off / 4;
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv0 = qp[h0 * 32 + lane], qv1 = qp[h1 * 32 + lane], qv2 = qp[h2 * 32 + lane];
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = first + sg;
        #pragma clang loop unroll_count(6)
        for (; j + 1024 <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
        #pragma clang loop unroll_count(6)
        for (; j <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) {
        top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
    }
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = exp(((float(j & 255u)) * 0.001f) - top0);
            float e1 = exp(((float(j & 255u)) * 0.001f) - top1);
            float e2 = exp(((float(j & 255u)) * 0.001f) - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(j * 8 + kv) * 32 + lane]);
            float e0 = exp(((float(j & 255u)) * 0.001f) - top0);
            float e1 = exp(((float(j & 255u)) * 0.001f) - top1);
            float e2 = exp(((float(j & 255u)) * 0.001f) - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
        }
    }
    if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
    accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *skp = sink + off;
    device const float4 *gp = gate + off / 4;
    device float4 *op = out + off / 4;
#define FINAL_HEAD(M, HH, ZT, AT) \
    { \
        float zz = 0; float4 aa = 0; \
        for (uint i = 0; i < 8; i++) { zz += zs[M][i]; aa += accs[M][i][lane]; } \
        float open = sigmoid(ZT + log(zz) - skp[HH]); \
        float4 gg = gp[HH * 32 + lane], oo = aa / zz * open; \
        op[HH * 32 + lane] = float4(bf(oo.x * sigmoid(gg.x)), bf(oo.y * sigmoid(gg.y)), \
                                    bf(oo.z * sigmoid(gg.z)), bf(oo.w * sigmoid(gg.w))); \
    }
    FINAL_HEAD(0, h0, top0, acc0)
    FINAL_HEAD(1, h1, top1, acc1)
    FINAL_HEAD(2, h2, top2, acc2)
#undef FINAL_HEAD
}


// ---- attn_nosum ----
kernel void attn_nosum(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *sink [[buffer(4)]],
                            device const float4 *gate [[buffer(5)]],
                            device float *score [[buffer(6)]],
                            device float4 *out [[buffer(7)]],
                            constant AttnChunkArgs &a [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = group % 8;
    if (g >= 8) return;
    uint t = group / 8, off = t * a.stride;
    uint pos = a.pos + t;
    uint first = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    bool dyn = a.window == 0;
    uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    threadgroup float tops[3][8], zs[3][8];
    threadgroup float4 accs[3][8][32];
    device const float4 *qp = q + off / 4;
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv0 = qp[h0 * 32 + lane], qv1 = qp[h1 * 32 + lane], qv2 = qp[h2 * 32 + lane];
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = dot(qv0, kf) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = dot(qv1, kf) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = dot(qv2, kf) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = first + sg;
        #pragma clang loop unroll_count(6)
        for (; j + 1024 <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            float s0 = dot(qv0, kf) / sqrt(128.0f);
            float s1 = dot(qv1, kf) / sqrt(128.0f);
            float s2 = dot(qv2, kf) / sqrt(128.0f);
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
        #pragma clang loop unroll_count(6)
        for (; j <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = dot(qv0, kf) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = dot(qv1, kf) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = dot(qv2, kf) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) {
        top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
    }
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(j * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
        }
    }
    if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
    accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *skp = sink + off;
    device const float4 *gp = gate + off / 4;
    device float4 *op = out + off / 4;
#define FINAL_HEAD(M, HH, ZT, AT) \
    { \
        float zz = 0; float4 aa = 0; \
        for (uint i = 0; i < 8; i++) { zz += zs[M][i]; aa += accs[M][i][lane]; } \
        float open = sigmoid(ZT + log(zz) - skp[HH]); \
        float4 gg = gp[HH * 32 + lane], oo = aa / zz * open; \
        op[HH * 32 + lane] = float4(bf(oo.x * sigmoid(gg.x)), bf(oo.y * sigmoid(gg.y)), \
                                    bf(oo.z * sigmoid(gg.z)), bf(oo.w * sigmoid(gg.w))); \
    }
    FINAL_HEAD(0, h0, top0, acc0)
    FINAL_HEAD(1, h1, top1, acc1)
    FINAL_HEAD(2, h2, top2, acc2)
#undef FINAL_HEAD
}


// ---- attn_nov ----
kernel void attn_nov(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *sink [[buffer(4)]],
                            device const float4 *gate [[buffer(5)]],
                            device float *score [[buffer(6)]],
                            device float4 *out [[buffer(7)]],
                            constant AttnChunkArgs &a [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = group % 8;
    if (g >= 8) return;
    uint t = group / 8, off = t * a.stride;
    uint pos = a.pos + t;
    uint first = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    bool dyn = a.window == 0;
    uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    threadgroup float tops[3][8], zs[3][8];
    threadgroup float4 accs[3][8][32];
    device const float4 *qp = q + off / 4;
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv0 = qp[h0 * 32 + lane], qv1 = qp[h1 * 32 + lane], qv2 = qp[h2 * 32 + lane];
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = first + sg;
        #pragma clang loop unroll_count(6)
        for (; j + 1024 <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
        #pragma clang loop unroll_count(6)
        for (; j <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) {
        top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
    }
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(j * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
        }
    }
    if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
    accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *skp = sink + off;
    device const float4 *gp = gate + off / 4;
    device float4 *op = out + off / 4;
#define FINAL_HEAD(M, HH, ZT, AT) \
    { \
        float zz = 0; float4 aa = 0; \
        for (uint i = 0; i < 8; i++) { zz += zs[M][i]; aa += accs[M][i][lane]; } \
        float open = sigmoid(ZT + log(zz) - skp[HH]); \
        float4 gg = gp[HH * 32 + lane], oo = aa / zz * open; \
        op[HH * 32 + lane] = float4(bf(oo.x * sigmoid(gg.x)), bf(oo.y * sigmoid(gg.y)), \
                                    bf(oo.z * sigmoid(gg.z)), bf(oo.w * sigmoid(gg.w))); \
    }
    FINAL_HEAD(0, h0, top0, acc0)
    FINAL_HEAD(1, h1, top1, acc1)
    FINAL_HEAD(2, h2, top2, acc2)
#undef FINAL_HEAD
}


// ---- attn_nobias ----
kernel void attn_nobias(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *sink [[buffer(4)]],
                            device const float4 *gate [[buffer(5)]],
                            device float *score [[buffer(6)]],
                            device float4 *out [[buffer(7)]],
                            constant AttnChunkArgs &a [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = group % 8;
    if (g >= 8) return;
    uint t = group / 8, off = t * a.stride;
    uint pos = a.pos + t;
    uint first = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    bool dyn = a.window == 0;
    uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    threadgroup float tops[3][8], zs[3][8];
    threadgroup float4 accs[3][8][32];
    device const float4 *qp = q + off / 4;
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv0 = qp[h0 * 32 + lane], qv1 = qp[h1 * 32 + lane], qv2 = qp[h2 * 32 + lane];
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = first + sg;
        #pragma clang loop unroll_count(6)
        for (; j + 1024 <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
        #pragma clang loop unroll_count(6)
        for (; j <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) {
        top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
    }
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(j * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
        }
    }
    if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
    accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *skp = sink + off;
    device const float4 *gp = gate + off / 4;
    device float4 *op = out + off / 4;
#define FINAL_HEAD(M, HH, ZT, AT) \
    { \
        float zz = 0; float4 aa = 0; \
        for (uint i = 0; i < 8; i++) { zz += zs[M][i]; aa += accs[M][i][lane]; } \
        float open = sigmoid(ZT + log(zz) - skp[HH]); \
        float4 gg = gp[HH * 32 + lane], oo = aa / zz * open; \
        op[HH * 32 + lane] = float4(bf(oo.x * sigmoid(gg.x)), bf(oo.y * sigmoid(gg.y)), \
                                    bf(oo.z * sigmoid(gg.z)), bf(oo.w * sigmoid(gg.w))); \
    }
    FINAL_HEAD(0, h0, top0, acc0)
    FINAL_HEAD(1, h1, top1, acc1)
    FINAL_HEAD(2, h2, top2, acc2)
#undef FINAL_HEAD
}


// ---- attn_sharedscore ----
kernel void attn_sharedscore(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *sink [[buffer(4)]],
                            device const float4 *gate [[buffer(5)]],
                            device float *score [[buffer(6)]],
                            device float4 *out [[buffer(7)]],
                            constant AttnChunkArgs &a [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = group % 8;
    if (g >= 8) return;
    uint t = group / 8, off = t * a.stride;
    uint pos = a.pos + t;
    uint first = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    bool dyn = a.window == 0;
    uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    threadgroup float tops[3][8], zs[3][8];
    threadgroup float scoresS[3][1024];
    threadgroup float4 accs[3][8][32];
    device const float4 *qp = q + off / 4;
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv0 = qp[h0 * 32 + lane], qv1 = qp[h1 * 32 + lane], qv2 = qp[h2 * 32 + lane];
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                scoresS[0][j - first] = s0;
                scoresS[1][j - first] = s1;
                scoresS[2][j - first] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = first + sg;
        #pragma clang loop unroll_count(6)
        for (; j + 1024 <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
                scoresS[0][j - first] = s0;
                scoresS[1][j - first] = s1;
                scoresS[2][j - first] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
        #pragma clang loop unroll_count(6)
        for (; j <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                scoresS[0][j - first] = s0;
                scoresS[1][j - first] = s1;
                scoresS[2][j - first] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) {
        top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
    }
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = exp(scoresS[0][j - first] - top0);
            float e1 = exp(scoresS[1][j - first] - top1);
            float e2 = exp(scoresS[2][j - first] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(j * 8 + kv) * 32 + lane]);
            float e0 = exp(scoresS[0][j - first] - top0);
            float e1 = exp(scoresS[1][j - first] - top1);
            float e2 = exp(scoresS[2][j - first] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
        }
    }
    if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
    accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *skp = sink + off;
    device const float4 *gp = gate + off / 4;
    device float4 *op = out + off / 4;
#define FINAL_HEAD(M, HH, ZT, AT) \
    { \
        float zz = 0; float4 aa = 0; \
        for (uint i = 0; i < 8; i++) { zz += zs[M][i]; aa += accs[M][i][lane]; } \
        float open = sigmoid(ZT + log(zz) - skp[HH]); \
        float4 gg = gp[HH * 32 + lane], oo = aa / zz * open; \
        op[HH * 32 + lane] = float4(bf(oo.x * sigmoid(gg.x)), bf(oo.y * sigmoid(gg.y)), \
                                    bf(oo.z * sigmoid(gg.z)), bf(oo.w * sigmoid(gg.w))); \
    }
    FINAL_HEAD(0, h0, top0, acc0)
    FINAL_HEAD(1, h1, top1, acc1)
    FINAL_HEAD(2, h2, top2, acc2)
#undef FINAL_HEAD
}
// ---- attn_v4 ----
kernel void attn_v4(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *sink [[buffer(4)]],
                            device const float4 *gate [[buffer(5)]],
                            device float *score [[buffer(6)]],
                            device float4 *out [[buffer(7)]],
                            constant AttnChunkArgs &a [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = group % 8;
    if (g >= 8) return;
    uint t = group / 8, off = t * a.stride;
    uint pos = a.pos + t;
    uint first = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    bool dyn = a.window == 0;
    uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    threadgroup float tops[3][8], zs[3][8];
    threadgroup float4 accs[3][8][32];
    device const float4 *qp = q + off / 4;
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv0 = qp[h0 * 32 + lane], qv1 = qp[h1 * 32 + lane], qv2 = qp[h2 * 32 + lane];
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = first + sg;
        #pragma clang loop unroll_count(6)
        for (; j + 1024 <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
        #pragma clang loop unroll_count(6)
        for (; j <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) {
        top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
    }
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(4)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(4)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(j * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
        }
    }
    if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
    accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *skp = sink + off;
    device const float4 *gp = gate + off / 4;
    device float4 *op = out + off / 4;
#define FINAL_HEAD(M, HH, ZT, AT) \
    { \
        float zz = 0; float4 aa = 0; \
        for (uint i = 0; i < 8; i++) { zz += zs[M][i]; aa += accs[M][i][lane]; } \
        float open = sigmoid(ZT + log(zz) - skp[HH]); \
        float4 gg = gp[HH * 32 + lane], oo = aa / zz * open; \
        op[HH * 32 + lane] = float4(bf(oo.x * sigmoid(gg.x)), bf(oo.y * sigmoid(gg.y)), \
                                    bf(oo.z * sigmoid(gg.z)), bf(oo.w * sigmoid(gg.w))); \
    }
    FINAL_HEAD(0, h0, top0, acc0)
    FINAL_HEAD(1, h1, top1, acc1)
    FINAL_HEAD(2, h2, top2, acc2)
#undef FINAL_HEAD
}




// ---- attn_v8 ----
kernel void attn_v8(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *sink [[buffer(4)]],
                            device const float4 *gate [[buffer(5)]],
                            device float *score [[buffer(6)]],
                            device float4 *out [[buffer(7)]],
                            constant AttnChunkArgs &a [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = group % 8;
    if (g >= 8) return;
    uint t = group / 8, off = t * a.stride;
    uint pos = a.pos + t;
    uint first = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    bool dyn = a.window == 0;
    uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    threadgroup float tops[3][8], zs[3][8];
    threadgroup float4 accs[3][8][32];
    device const float4 *qp = q + off / 4;
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv0 = qp[h0 * 32 + lane], qv1 = qp[h1 * 32 + lane], qv2 = qp[h2 * 32 + lane];
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = first + sg;
        #pragma clang loop unroll_count(6)
        for (; j + 1024 <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
        #pragma clang loop unroll_count(6)
        for (; j <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) {
        top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
    }
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(8)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(8)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(j * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - top0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - top1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
        }
    }
    if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
    accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *skp = sink + off;
    device const float4 *gp = gate + off / 4;
    device float4 *op = out + off / 4;
#define FINAL_HEAD(M, HH, ZT, AT) \
    { \
        float zz = 0; float4 aa = 0; \
        for (uint i = 0; i < 8; i++) { zz += zs[M][i]; aa += accs[M][i][lane]; } \
        float open = sigmoid(ZT + log(zz) - skp[HH]); \
        float4 gg = gp[HH * 32 + lane], oo = aa / zz * open; \
        op[HH * 32 + lane] = float4(bf(oo.x * sigmoid(gg.x)), bf(oo.y * sigmoid(gg.y)), \
                                    bf(oo.z * sigmoid(gg.z)), bf(oo.w * sigmoid(gg.w))); \
    }
    FINAL_HEAD(0, h0, top0, acc0)
    FINAL_HEAD(1, h1, top1, acc1)
    FINAL_HEAD(2, h2, top2, acc2)
#undef FINAL_HEAD
}




// ---- attn_sharedscore_v4 ----
kernel void attn_sharedscore_v4(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *sink [[buffer(4)]],
                            device const float4 *gate [[buffer(5)]],
                            device float *score [[buffer(6)]],
                            device float4 *out [[buffer(7)]],
                            constant AttnChunkArgs &a [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = group % 8;
    if (g >= 8) return;
    uint t = group / 8, off = t * a.stride;
    uint pos = a.pos + t;
    uint first = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    bool dyn = a.window == 0;
    uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    threadgroup float tops[3][8], zs[3][8];
    threadgroup float scoresS[3][1024];
    threadgroup float4 accs[3][8][32];
    device const float4 *qp = q + off / 4;
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv0 = qp[h0 * 32 + lane], qv1 = qp[h1 * 32 + lane], qv2 = qp[h2 * 32 + lane];
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                scoresS[0][j - first] = s0;
                scoresS[1][j - first] = s1;
                scoresS[2][j - first] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = first + sg;
        #pragma clang loop unroll_count(6)
        for (; j + 1024 <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
                scoresS[0][j - first] = s0;
                scoresS[1][j - first] = s1;
                scoresS[2][j - first] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
        #pragma clang loop unroll_count(6)
        for (; j <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                scoresS[0][j - first] = s0;
                scoresS[1][j - first] = s1;
                scoresS[2][j - first] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) {
        top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
    }
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(4)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = exp(scoresS[0][j - first] - top0);
            float e1 = exp(scoresS[1][j - first] - top1);
            float e2 = exp(scoresS[2][j - first] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(4)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(j * 8 + kv) * 32 + lane]);
            float e0 = exp(scoresS[0][j - first] - top0);
            float e1 = exp(scoresS[1][j - first] - top1);
            float e2 = exp(scoresS[2][j - first] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
        }
    }
    if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
    accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *skp = sink + off;
    device const float4 *gp = gate + off / 4;
    device float4 *op = out + off / 4;
#define FINAL_HEAD(M, HH, ZT, AT) \
    { \
        float zz = 0; float4 aa = 0; \
        for (uint i = 0; i < 8; i++) { zz += zs[M][i]; aa += accs[M][i][lane]; } \
        float open = sigmoid(ZT + log(zz) - skp[HH]); \
        float4 gg = gp[HH * 32 + lane], oo = aa / zz * open; \
        op[HH * 32 + lane] = float4(bf(oo.x * sigmoid(gg.x)), bf(oo.y * sigmoid(gg.y)), \
                                    bf(oo.z * sigmoid(gg.z)), bf(oo.w * sigmoid(gg.w))); \
    }
    FINAL_HEAD(0, h0, top0, acc0)
    FINAL_HEAD(1, h1, top1, acc1)
    FINAL_HEAD(2, h2, top2, acc2)
#undef FINAL_HEAD
}




// ---- attn_sharedscore_v8 ----
kernel void attn_sharedscore_v8(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *sink [[buffer(4)]],
                            device const float4 *gate [[buffer(5)]],
                            device float *score [[buffer(6)]],
                            device float4 *out [[buffer(7)]],
                            constant AttnChunkArgs &a [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint g = group % 8;
    if (g >= 8) return;
    uint t = group / 8, off = t * a.stride;
    uint pos = a.pos + t;
    uint first = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    bool dyn = a.window == 0;
    uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    threadgroup float tops[3][8], zs[3][8];
    threadgroup float scoresS[3][1024];
    threadgroup float4 accs[3][8][32];
    device const float4 *qp = q + off / 4;
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv0 = qp[h0 * 32 + lane], qv1 = qp[h1 * 32 + lane], qv2 = qp[h2 * 32 + lane];
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(6)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                scoresS[0][j - first] = s0;
                scoresS[1][j - first] = s1;
                scoresS[2][j - first] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = first + sg;
        #pragma clang loop unroll_count(6)
        for (; j + 1024 <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
            if (lane == 0) {
                scoresS[0][j - first] = s0;
                scoresS[1][j - first] = s1;
                scoresS[2][j - first] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
        #pragma clang loop unroll_count(6)
        for (; j <= pos; j += 8) {
            float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + bp[h0 * 1024 + dist];
            float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + bp[h1 * 1024 + dist];
            float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                scoresS[0][j - first] = s0;
                scoresS[1][j - first] = s1;
                scoresS[2][j - first] = s2;
            }
            top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
        }
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) {
        top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
    }
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    if (!dyn) {
        uint row = (first + sg) % RING;
        #pragma clang loop unroll_count(8)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = exp(scoresS[0][j - first] - top0);
            float e1 = exp(scoresS[1][j - first] - top1);
            float e2 = exp(scoresS[2][j - first] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(8)
        for (uint j = first + sg; j <= pos; j += 8) {
            float4 vf = widen(V[(j * 8 + kv) * 32 + lane]);
            float e0 = exp(scoresS[0][j - first] - top0);
            float e1 = exp(scoresS[1][j - first] - top1);
            float e2 = exp(scoresS[2][j - first] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
        }
    }
    if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
    accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    device const float *skp = sink + off;
    device const float4 *gp = gate + off / 4;
    device float4 *op = out + off / 4;
#define FINAL_HEAD(M, HH, ZT, AT) \
    { \
        float zz = 0; float4 aa = 0; \
        for (uint i = 0; i < 8; i++) { zz += zs[M][i]; aa += accs[M][i][lane]; } \
        float open = sigmoid(ZT + log(zz) - skp[HH]); \
        float4 gg = gp[HH * 32 + lane], oo = aa / zz * open; \
        op[HH * 32 + lane] = float4(bf(oo.x * sigmoid(gg.x)), bf(oo.y * sigmoid(gg.y)), \
                                    bf(oo.z * sigmoid(gg.z)), bf(oo.w * sigmoid(gg.w))); \
    }
    FINAL_HEAD(0, h0, top0, acc0)
    FINAL_HEAD(1, h1, top1, acc1)
    FINAL_HEAD(2, h2, top2, acc2)
#undef FINAL_HEAD
}



