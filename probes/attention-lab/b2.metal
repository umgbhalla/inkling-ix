// Lane B2: complete plain-exp one-pass attention kernel, Q=8 queries per SIMD group, C=8 key chains.
// fp32 q x BF16 K, then fp32 P x BF16 V via simdgroup 8x8 matrix units.
// Exact per-query window mask (including partly filled 8-key blocks), bias by distance,
// z = sum exp(s), sink, gate, and bf16-rounded real outputs. No max pass (bounded scores).
#include "common.h"
struct B2Args { uint pos, stride, cap, window, tokens; };
kernel void attention_b2(device const float4 *q [[buffer(0)]],
                         device const ushort4 *K [[buffer(1)]],
                         device const ushort4 *V [[buffer(2)]],
                         device const float *bias [[buffer(3)]],
                         device const float *sink [[buffer(4)]],
                         device const float4 *gate [[buffer(5)]],
                         device float *score [[buffer(6)]],
                         device float4 *out [[buffer(7)]],
                         constant B2Args &a [[buffer(8)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint Q = 8, C = 8;
    uint qCount = 3 * a.tokens;
    uint blocksPerKv = (qCount + Q - 1) / Q;
    uint kv = group / blocksPerKv, blk = group % blocksPerKv;
    uint baseQid = blk * Q;
    if (baseQid >= qCount) return;
    uint lastQid = min(baseQid + Q, qCount) - 1;
    uint tmin = baseQid / 3, tmax = lastQid / 3;
    bool dyn = a.window == 0;
    uint firstMin = dyn ? 0 : (a.pos + tmin + 1 > a.window ? a.pos + tmin + 1 - a.window : 0);
    uint lastMax = a.pos + tmax;
    uint b0 = firstMin / 8, b1 = lastMax / 8;
    device const float *qf = (device const float *)q;
    device const bfloat *Kb = (device const bfloat *)K;
    device const bfloat *Vb = (device const bfloat *)V;
    // Lane's two cells in an 8x8 simdgroup matrix (Morton layout from GEMMHeaders).
    uint mrow = ((lane & 7) >> 1) + ((lane & 16) ? 4 : 0);
    uint colpair = ((lane & 8) ? 2 : 0) + (lane & 1);
    uint col0 = 2 * colpair, col1 = col0 + 1;
    uint qid = baseQid + mrow;
    bool rowValid = qid < qCount;
    uint qt = rowValid ? qid / 3 : 0;
    uint qhead = rowValid ? 3 * kv + qid % 3 : 0;
    uint qpos = a.pos + qt;
    uint qfirst = dyn ? 0 : (qpos + 1 > a.window ? qpos + 1 - a.window : 0);
    // Preload the 16 query 8x8 tiles (128 dims) directly into matrix registers.
    simdgroup_float8x8 qm[16];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 16; d++) {
        thread float2 &qe = mine(qm[d]);
        if (rowValid) {
            uint base = qt * a.stride + qhead * 128 + d * 8;
            qe.x = qf[base + col0];
            qe.y = qf[base + col1];
        } else { qe.x = 0.0f; qe.y = 0.0f; }
    }
    simdgroup_float8x8 acc[16];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < 16; c++) acc[c] = simdgroup_float8x8(0.0f);
    float zown = 0.0f;
    uint rem = b0 % C;
    uint start = b0 + ((sg + C - rem) % C);
    for (uint b = start; b <= b1; b += C) {
        uint j0 = b * 8;
        uint row0 = dyn ? j0 : j0 % RING;
        simdgroup_float8x8 s = simdgroup_float8x8(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16; d++) {
            simdgroup_bfloat8x8 km;
            simdgroup_load(km, Kb + row0 * 1024 + kv * 128 + d * 8, 1024, ulong2(0), true);
            simdgroup_multiply_accumulate(s, qm[d], km, s);
        }
        // Exact per-element scale, bias (distance), mask, plain exp(s).
        thread float2 &se = mine(s);
        uint j0c = j0 + col0, j1c = j0 + col1;
        bool ok0 = rowValid && j0c >= qfirst && j0c <= qpos;
        bool ok1 = rowValid && j1c >= qfirst && j1c <= qpos;
        float e0 = 0.0f, e1 = 0.0f;
        if (ok0) {
            float sc = se.x / sqrt(128.0f);
            uint dist = qpos - j0c;
            if (!dyn || dist < 1024) sc += bias[qt * a.stride + qhead * 1024 + dist];
            e0 = exp(sc);
        }
        if (ok1) {
            float sc = se.y / sqrt(128.0f);
            uint dist = qpos - j1c;
            if (!dyn || dist < 1024) sc += bias[qt * a.stride + qhead * 1024 + dist];
            e1 = exp(sc);
        }
        se.x = e0; se.y = e1;
        zown += e0 + e1;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 16; c++) {
            simdgroup_bfloat8x8 vm;
            simdgroup_load(vm, Vb + row0 * 1024 + kv * 128 + c * 8, 1024);
            simdgroup_multiply_accumulate(acc[c], s, vm, acc[c]);
        }
    }
    // Reduce z across the four lanes holding one matrix row (xor 1 and xor 8).
    float z = zown;
    z += simd_shuffle_xor(z, 1);
    z += simd_shuffle_xor(z, 8);
    // 3-level tree join of the 8 chains: distances 4, 2, 1 (6 barriers instead of 14).
    threadgroup float sacc[4 * 1024];
    threadgroup float sz[4 * 8];
    uint rep = ((mrow & 3) << 1) | ((mrow & 4) ? 16 : 0);
    #pragma clang loop unroll(full)
    for (uint round = 0; round < 3; round++) {
        uint dist = 4u >> round;
        if (sg >= dist && sg < 2 * dist) {
            uint slot = sg - dist;
            #pragma clang loop unroll(full)
            for (uint ct = 0; ct < 16; ct++) {
                thread float2 &e = mine(acc[ct]);
                uint base = slot * 1024 + mrow * 128 + ct * 8;
                sacc[base + col0] = e.x;
                sacc[base + col1] = e.y;
            }
            if (lane == rep) sz[slot * 8 + mrow] = z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < dist) {
            uint slot = sg;
            #pragma clang loop unroll(full)
            for (uint ct = 0; ct < 16; ct++) {
                thread float2 &e = mine(acc[ct]);
                uint base = slot * 1024 + mrow * 128 + ct * 8;
                e.x += sacc[base + col0];
                e.y += sacc[base + col1];
            }
            z += sz[slot * 8 + mrow];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg != 0 || !rowValid) return;
    float open = sigmoid(log(z) - sink[qt * a.stride + qhead]);
    device const float *gf = (device const float *)gate;
    device float *of = (device float *)out;
    #pragma clang loop unroll(full)
    for (uint ct = 0; ct < 16; ct++) {
        thread float2 &e = mine(acc[ct]);
        uint d0 = ct * 8 + col0, d1 = ct * 8 + col1;
        uint base = qt * a.stride + qhead * 128;
        float o0 = e.x / z * open;
        float o1 = e.y / z * open;
        of[base + d0] = bf(o0 * sigmoid(gf[base + d0]));
        of[base + d1] = bf(o1 * sigmoid(gf[base + d1]));
    }
}
