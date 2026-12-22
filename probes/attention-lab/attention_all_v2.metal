// Lane B4: one-token attention in matrix-chain order without matrix units.
// 24 groups x 256 threads; phase 1 identical to attention_all; phase 2/3/join/ending replaced.
#include "common.h"
constant float QK_LIMIT = 22.627416997969522f, REL_LIMIT = 8.0f;
inline float clip_gain(float ss, float limit) { return min(1.0f, limit / (sqrt(ss) + EPS)); }
struct AttentionAllArgs { uint pos, first, cap, dynamic; float tau; };
kernel void attention_all_v2(
    device const float *kraw [[buffer(0)]], device const float *vraw [[buffer(1)]],
    device float *khist [[buffer(2)]], device float *vhist [[buffer(3)]],
    device const ushort *kw [[buffer(4)]], device const ushort *vw [[buffer(5)]],
    device const float *ktap [[buffer(6)]], device const float *vtap [[buffer(7)]],
    device ushort *K [[buffer(8)]], device ushort *V [[buffer(9)]],
    device const float *qraw [[buffer(10)]], device const float *rel [[buffer(11)]],
    device const ushort *qscale [[buffer(12)]], device const ushort *rscale [[buffer(13)]],
    device const ushort *proj [[buffer(14)]], device const float *sink [[buffer(15)]],
    device const float4 *gate [[buffer(16)]], device float4 *out [[buffer(17)]],
    device float *qout [[buffer(18)]], device float *scoreOut [[buffer(19)]],
    constant AttentionAllArgs &a [[buffer(20)]],
    uint head [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint kv = head / 3, kvbase = kv * 128;
    threadgroup float partQ[4], partK[4], partV[4];
    threadgroup float qcur[128], kcur[128], vcur[128];
    threadgroup float biasS[1024];
    threadgroup float scoresS[1040];
    threadgroup float4 jacc[4][32];
    threadgroup float jz[4];
    bool dyn = a.dynamic != 0;
    uint c = kvbase + tid;
    uint qi = tid & 127;
    uint qc = head * 128 + qi;
    float yk = 0, yv = 0, qrawv = 0;
    if (tid < 128) {
        float2 now = float2(kraw[c], vraw[c]), acc = 0;
        if (head % 3 == 0) {
            khist[(a.pos % PAST) * H + c] = now.x;
            vhist[(a.pos % PAST) * H + c] = now.y;
        }
        for (uint i = 0; i < 4; i++) {
            uint lag = dyn ? i : 3 - i;
            float2 x = lag == 0 ? now : float2(khist[((a.pos - lag) % PAST) * H + c],
                                                vhist[((a.pos - lag) % PAST) * H + c]);
            float2 w = dyn
                ? float2(widen(kw[lag * 1024 + c]) + ktap[kv * 4 + lag],
                         widen(vw[lag * 1024 + c]) + vtap[kv * 4 + lag])
                : float2(widen(kw[c * 4 + i]), widen(vw[c * 4 + i]));
            acc = fma(w, x, acc);
        }
        float2 y = (acc + now) / (dyn ? 3.0f : sqrt(5.0f));
        yk = bf(y.x); yv = bf(y.y);
        float2 ss = simd_sum(float2(yk * yk, yv * yv));
        if (simd_is_first()) { partK[sg] = ss.x; partV[sg] = ss.y; }
    } else {
        qrawv = qraw[qc] * widen(qscale[qc]);
        float sq = simd_sum(qrawv * qrawv);
        if (simd_is_first()) partQ[sg - 4] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float sK = partK[0] + partK[1] + partK[2] + partK[3];
        float sV = partV[0] + partV[1] + partV[2] + partV[3];
        kcur[tid] = widen(bf_bits(yk * clip_gain(sK, QK_LIMIT)));
        vcur[tid] = widen(bf_bits(yv * (1.0f / sqrt(sV / 128 + EPS))));
        if (head % 3 == 0) {
            K[(dyn ? a.pos : a.pos % RING) * 1024 + c] = bf_bits(yk * clip_gain(sK, QK_LIMIT));
            V[(dyn ? a.pos : a.pos % RING) * 1024 + c] = bf_bits(yv * (1.0f / sqrt(sV / 128 + EPS)));
        }
    } else {
        float sQ = partQ[0] + partQ[1] + partQ[2] + partQ[3];
        float qv = bf(qrawv * clip_gain(sQ, QK_LIMIT));
        qcur[qi] = a.tau > 0 ? bf(qv * a.tau) : qv;
        qout[qc] = qcur[qi];
    }
    uint activeDist = min(a.pos, 1023u);
    if (tid <= activeDist) {
        float r[16];
        float rs = 0;
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16; d++) { r[d] = rel[head * 16 + d] * widen(rscale[head * 16 + d]); rs = fma(r[d], r[d], rs); }
        float rgain = clip_gain(rs, REL_LIMIT);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16; d++) {
            r[d] = bf(r[d] * rgain);
            if (a.tau > 0) r[d] = bf(r[d] * a.tau);
        }
        #pragma clang loop unroll_count(4)
        for (uint dist = tid; dist <= activeDist; dist += 256) {
            float b = 0;
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 16; d++) b = fma(r[d], widen(proj[d * 1024 + dist]), b);
            biasS[dist] = bf(b);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // ---- phase 2: scores, one key per lane, exact left-to-right fma chain ----
    uint b0 = a.first / 8, b1 = a.pos / 8;
    uint jStart = 8 * b0;
    uint rem = b0 % 8;
    uint firstB = b0 + ((sg + 8 - rem) % 8);
    uint nblk = firstB <= b1 ? (b1 - firstB) / 8 + 1 : 0;
    uint waves = (nblk + 3) / 4;
    for (uint wb = 0; wb < waves; wb += 4) {
        uint jkey[4]; uint rowK[4]; bool bvalid[4], kvalid[4], newest[4];
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; q++) {
            uint w = wb + q;
            uint ki = 4 * w + (lane >> 3);
            bool bv = ki < nblk;
            uint b = firstB + 8 * ki;
            uint j = 8 * b + (lane & 7);
            bool kv = bv && j >= a.first && j <= a.pos;
            bvalid[q] = bv; kvalid[q] = kv;
            jkey[q] = j;
            newest[q] = kv && (j == a.pos);
            rowK[q] = kv ? (dyn ? j : j % RING) : 0;
        }
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 32; g++) {
            float qx = qcur[g * 4], qy = qcur[g * 4 + 1], qz = qcur[g * 4 + 2], qw = qcur[g * 4 + 3];
            float4 kf0, kf1, kf2, kf3;
#define LOADK(Q, KF) \
            if (newest[Q]) KF = float4(kcur[g*4], kcur[g*4+1], kcur[g*4+2], kcur[g*4+3]); \
            else KF = widen(*(device const ushort4 *)(K + rowK[Q] * 1024 + kvbase + g * 4));
            LOADK(0, kf0) LOADK(1, kf1) LOADK(2, kf2) LOADK(3, kf3)
#undef LOADK
            s0 = fma(qx, kf0.x, s0); s1 = fma(qx, kf1.x, s1); s2 = fma(qx, kf2.x, s2); s3 = fma(qx, kf3.x, s3);
            s0 = fma(qy, kf0.y, s0); s1 = fma(qy, kf1.y, s1); s2 = fma(qy, kf2.y, s2); s3 = fma(qy, kf3.y, s3);
            s0 = fma(qz, kf0.z, s0); s1 = fma(qz, kf1.z, s1); s2 = fma(qz, kf2.z, s2); s3 = fma(qz, kf3.z, s3);
            s0 = fma(qw, kf0.w, s0); s1 = fma(qw, kf1.w, s1); s2 = fma(qw, kf2.w, s2); s3 = fma(qw, kf3.w, s3);
        }
        float es[4]; es[0] = 0; es[1] = 0; es[2] = 0; es[3] = 0;
        float sv[4] = {s0, s1, s2, s3};
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; q++) {
            if (bvalid[q]) {
                float e = 0.0f;
                if (kvalid[q]) {
                    float sc = sv[q] / sqrt(128.0f);
                    uint dist = a.pos - jkey[q];
                    if (!dyn || dist < 1024) sc += biasS[dist];
                    e = exp(sc);
                }
                es[q] = e;
                if (!dyn) scoresS[jkey[q] - jStart] = e;
                else if (kvalid[q]) scoreOut[head * a.cap + jkey[q]] = e;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    // ---- phase 3: values chain + z pair sums ----
    float4 acc = float4(0.0f);
    float p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    for (uint ki = 0; ki < nblk; ki++) {
        uint b = firstB + 8 * ki;
        uint j0 = 8 * b;
        #pragma clang loop unroll(full)
        for (uint pair = 0; pair < 4; pair++) {
            uint ja = j0 + 2 * pair, jb = ja + 1;
            float ea = !dyn ? scoresS[ja - jStart] : (ja <= a.pos ? scoreOut[head * a.cap + ja] : 0.0f);
            float eb = !dyn ? scoresS[jb - jStart] : (jb <= a.pos ? scoreOut[head * a.cap + jb] : 0.0f);
            float4 va, vb;
            if (ja == a.pos) va = float4(vcur[lane*4], vcur[lane*4+1], vcur[lane*4+2], vcur[lane*4+3]);
            else { uint r = dyn ? ja : ja % RING; va = widen(*(device const ushort4 *)(V + r * 1024 + kvbase + lane * 4)); }
            if (jb == a.pos) vb = float4(vcur[lane*4], vcur[lane*4+1], vcur[lane*4+2], vcur[lane*4+3]);
            else { uint r = dyn ? jb : jb % RING; vb = widen(*(device const ushort4 *)(V + r * 1024 + kvbase + lane * 4)); }
            acc = fma(float4(ea), va, acc);
            acc = fma(float4(eb), vb, acc);
            if (pair == 0) p0 += ea + eb;
            else if (pair == 1) p1 += ea + eb;
            else if (pair == 2) p2 += ea + eb;
            else p3 += ea + eb;
        }
    }
    float z = (p0 + p1) + (p2 + p3);
    // ---- tree join: distances 4, 2, 1 ----
    #pragma clang loop unroll(full)
    for (uint round = 0; round < 3; round++) {
        uint dist = 4u >> round;
        if (sg >= dist && sg < 2 * dist) {
            uint slot = sg - dist;
            jacc[slot][lane] = acc;
            if (lane == 0) jz[slot] = z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < dist) {
            uint slot = sg;
            acc += jacc[slot][lane];
            z += jz[slot];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg != 0) return;
    float open = sigmoid(log(z) - sink[head]);
    float4 g = gate[head * 32 + lane], o = acc / z * open;
    out[head * 32 + lane] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                                   bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}
