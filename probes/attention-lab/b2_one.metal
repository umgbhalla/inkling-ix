// Lane B3 one-token fused path: 8 groups (one per KV head) x 256 threads.
// Phase 1: first 128 threads run kv_store formulas/order, other 128 run query formulas/order
// for the 3 query heads, staging K/V in global cache and q/bias in threadgroup memory.
// Phase 2: same B2 core/order (including 3-level tree chain join) reading q and bias from threadgroup.
#include "common.h"
constant float QK_LIMIT = 22.627416997969522f, REL_LIMIT = 8.0f;
inline float clip_gain(float ss, float limit) { return min(1.0f, limit / (sqrt(ss) + EPS)); }
struct B2OneArgs { uint pos, window, dynamic, tauBits; };
kernel void attention_b2_one(device const float *kraw [[buffer(0)]],
                             device const float *vraw [[buffer(1)]],
                             device float *khist [[buffer(2)]],
                             device float *vhist [[buffer(3)]],
                             device const ushort *kw [[buffer(4)]],
                             device const ushort *vw [[buffer(5)]],
                             device const float *ktap [[buffer(6)]],
                             device const float *vtap [[buffer(7)]],
                             device ushort *K [[buffer(8)]],
                             device ushort *V [[buffer(9)]],
                             device const float *qraw [[buffer(10)]],
                             device const float *rel [[buffer(11)]],
                             device const ushort *qscale [[buffer(12)]],
                             device const ushort *rscale [[buffer(13)]],
                             device const ushort *proj [[buffer(14)]],
                             device const float *sink [[buffer(15)]],
                             device const float4 *gate [[buffer(16)]],
                             device float4 *out [[buffer(17)]],
                             device float *qout [[buffer(18)]],
                             constant B2OneArgs &a [[buffer(19)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint Q = 8, C = 8;
    uint kv = group;
    bool dyn = a.dynamic != 0;
    uint pos = a.pos;
    float tau = as_type<float>(a.tauBits);
    threadgroup float sacc[4 * 1024];
    threadgroup float sz[4 * 8];
    threadgroup float biasS[3][1024];
    threadgroup float qS[3][128];
    threadgroup float2 partKV[4];
    threadgroup float partQ[3][4];
    // ---------------- phase 1: KV (tid < 128) and Q (tid >= 128) ----------------
    float kvYx = 0.0f, kvYy = 0.0f;
    float qx[3] = {0.0f, 0.0f, 0.0f};
    uint c = kv * 128 + tid;
    if (tid < 128) {
        float2 now = float2(kraw[c], vraw[c]), acc = 0;
        if (dyn) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; i++) {
                uint lag = i, old = ((pos - lag) % PAST) * H + c;
                float2 x = lag == 0 ? now : float2(khist[old], vhist[old]);
                float2 w = float2(widen(kw[lag * 1024 + c]) + ktap[kv * 4 + lag],
                                 widen(vw[lag * 1024 + c]) + vtap[kv * 4 + lag]);
                acc = fma(w, x, acc);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; i++) {
                uint lag = 3 - i, old = ((pos - lag) % PAST) * H + c;
                float2 x = lag == 0 ? now : float2(khist[old], vhist[old]);
                float2 w = float2(widen(kw[c * 4 + i]), widen(vw[c * 4 + i]));
                acc = fma(w, x, acc);
            }
        }
        khist[(pos % PAST) * H + c] = now.x;
        vhist[(pos % PAST) * H + c] = now.y;
        float2 y = (acc + now) / (dyn ? 3.0f : sqrt(5.0f));
        y = float2(bf(y.x), bf(y.y));
        kvYx = y.x; kvYy = y.y;
        float2 s = simd_sum(y * y);
        if (simd_is_first()) partKV[sg] = s;
    } else {
        uint qi = tid - 128, sgL = sg - 4;
        for (uint h = 0; h < 3; h++) {
            uint head = 3 * kv + h, qc = head * 128 + qi;
            float x = qraw[qc] * widen(qscale[qc]);
            qx[h] = x;
            float sq = simd_sum(x * x);
            if (simd_is_first()) partQ[h][sgL] = sq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float2 s = partKV[0] + partKV[1] + partKV[2] + partKV[3];
        uint row = (dyn ? pos : pos % RING) * 1024 + c;
        K[row] = bf_bits(kvYx * clip_gain(s.x, QK_LIMIT));
        V[row] = bf_bits(kvYy * (1.0f / sqrt(s.y / 128 + EPS)));
    } else {
        uint qi = tid - 128;
        uint maxd = min(pos, 1023u);
        for (uint h = 0; h < 3; h++) {
            uint head = 3 * kv + h, qc = head * 128 + qi;
            float sQ = partQ[h][0] + partQ[h][1] + partQ[h][2] + partQ[h][3];
            float qv = bf(qx[h] * clip_gain(sQ, QK_LIMIT));
            float qval = tau > 0 ? bf(qv * tau) : qv;
            qS[h][qi] = qval;
            qout[qc] = qval;
            float r[16];
            float s = 0;
            for (uint d = 0; d < 16; d++) { r[d] = rel[head * 16 + d] * widen(rscale[head * 16 + d]); s = fma(r[d], r[d], s); }
            float gain = clip_gain(s, REL_LIMIT);
            for (uint d = 0; d < 16; d++) { r[d] = bf(r[d] * gain); r[d] = tau > 0 ? bf(r[d] * tau) : r[d]; }
            #pragma clang loop unroll_count(2)
            for (uint dist = qi; dist <= maxd; dist += 128) {
                float b = 0;
                for (uint d = 0; d < 16; d++) b = fma(r[d], widen(proj[d * 1024 + dist]), b);
                biasS[h][dist] = bf(b);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    // ---------------- phase 2: B2 core, 3 valid query rows (padding rows masked) ----------------
    uint mrow = ((lane & 7) >> 1) + ((lane & 16) ? 4 : 0);
    uint colpair = ((lane & 8) ? 2 : 0) + (lane & 1);
    uint col0 = 2 * colpair, col1 = col0 + 1;
    bool rowValid = mrow < 3;
    uint qhead = rowValid ? 3 * kv + mrow : 0;
    uint qpos = pos;
    uint qfirst = dyn ? 0 : (qpos + 1 > a.window ? qpos + 1 - a.window : 0);
    uint b0 = qfirst / 8, b1 = qpos / 8;
    device const bfloat *Kb = (device const bfloat *)K;
    device const bfloat *Vb = (device const bfloat *)V;
    simdgroup_float8x8 qm[16];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 16; d++) {
        thread float2 &qe = mine(qm[d]);
        if (rowValid) {
            qe.x = qS[mrow][d * 8 + col0];
            qe.y = qS[mrow][d * 8 + col1];
        } else { qe.x = 0.0f; qe.y = 0.0f; }
    }
    simdgroup_float8x8 acc[16];
    #pragma clang loop unroll(full)
    for (uint ct = 0; ct < 16; ct++) acc[ct] = simdgroup_float8x8(0.0f);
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
        thread float2 &se = mine(s);
        uint j0c = j0 + col0, j1c = j0 + col1;
        bool ok0 = rowValid && j0c >= qfirst && j0c <= qpos;
        bool ok1 = rowValid && j1c >= qfirst && j1c <= qpos;
        float e0 = 0.0f, e1 = 0.0f;
        if (ok0) {
            float sc = se.x / sqrt(128.0f);
            uint dist = qpos - j0c;
            if (!dyn || dist < 1024) sc += biasS[mrow][dist];
            e0 = exp(sc);
        }
        if (ok1) {
            float sc = se.y / sqrt(128.0f);
            uint dist = qpos - j1c;
            if (!dyn || dist < 1024) sc += biasS[mrow][dist];
            e1 = exp(sc);
        }
        se.x = e0; se.y = e1;
        zown += e0 + e1;
        #pragma clang loop unroll(full)
        for (uint ct = 0; ct < 16; ct++) {
            simdgroup_bfloat8x8 vm;
            simdgroup_load(vm, Vb + row0 * 1024 + kv * 128 + ct * 8, 1024);
            simdgroup_multiply_accumulate(acc[ct], s, vm, acc[ct]);
        }
    }
    float z = zown;
    z += simd_shuffle_xor(z, 1);
    z += simd_shuffle_xor(z, 8);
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
    float open = sigmoid(log(z) - sink[qhead]);
    device const float *gf = (device const float *)gate;
    device float *of = (device float *)out;
    #pragma clang loop unroll(full)
    for (uint ct = 0; ct < 16; ct++) {
        thread float2 &e = mine(acc[ct]);
        uint d0 = ct * 8 + col0, d1 = ct * 8 + col1;
        uint base = qhead * 128;
        float o0 = e.x / z * open;
        float o1 = e.y / z * open;
        of[base + d0] = bf(o0 * sigmoid(gf[base + d0]));
        of[base + d1] = bf(o1 * sigmoid(gf[base + d1]));
    }
}
