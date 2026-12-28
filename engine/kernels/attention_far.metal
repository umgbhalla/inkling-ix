// Global one-token attention split into 4096-position blocks. One threadgroup per (KV head, block):
// the three query heads that share a KV head read each K/V row once. Inside a block the 8 interleaved
// chains are the same chains attention_all uses (j = blockStart + sg, stride 8). A small join kernel
// takes the maximum over blocks in order, then the sums in order. With one block (pos < BLOCK_ROWS) the
// arithmetic order matches attention_all and the outputs are byte-identical.
#include "common.h"
constant float QK_LIMIT = 22.627416997969522f, REL_LIMIT = 8.0f;
inline float clip_gain(float ss, float limit) { return min(1.0f, limit / (sqrt(ss) + EPS)); }
struct GlobalBlockArgs { uint pos, cap, blocks; float tau; };
template <uint Team>
kernel void attention_blocks(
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
    device float *ptop [[buffer(20)]], device float *pz [[buffer(21)]],
    device float4 *pacc [[buffer(22)]], constant GlobalBlockArgs &a [[buffer(23)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint kv = group % 8, b = group / 8;
    uint kvbase = kv * 128;
    uint pos = a.pos, blocks = a.blocks;
    uint blockStart = b * BLOCK_ROWS;
    uint loopEnd = min(pos, blockStart + BLOCK_ROWS);  // newest position (pos) is handled by its own chain
    bool hasNewest = pos >= blockStart && pos < blockStart + BLOCK_ROWS;
    bool writeKV = b == 0;
    bool needKV = writeKV || hasNewest;
    bool needBias = blockStart + BLOCK_ROWS + 1022 >= pos;
    threadgroup float partQ[3][4], partK[4], partV[4];
    threadgroup float qcur[3][128], kcur[128], vcur[128];
    threadgroup float biasS[3][1024];
    threadgroup float tops[3][Team], zs[3][8];
    threadgroup float4 accs[3][8][32];
    uint c = kvbase + tid;
    uint qi = tid & 127;
    uint h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;
    float yk = 0, yv = 0;
    float qrawv[3] = {0, 0, 0};
    // ---- phase 1: KV (tid < 128) and 3-head Q (128 <= tid < 256) ----
    if (tid < 128) {
        if (needKV) {
            float2 now = float2(kraw[c], vraw[c]), acc = 0;
            if (writeKV) {
                khist[(pos % PAST) * H + c] = now.x;
                vhist[(pos % PAST) * H + c] = now.y;
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; i++) {
                uint lag = i;
                float2 x = lag == 0 ? now : float2(khist[((pos - lag) % PAST) * H + c],
                                                    vhist[((pos - lag) % PAST) * H + c]);
                float2 w = float2(widen(kw[lag * 1024 + c]) + ktap[kv * 4 + lag],
                                 widen(vw[lag * 1024 + c]) + vtap[kv * 4 + lag]);
                acc = fma(w, x, acc);
            }
            float2 y = (acc + now) / 3.0f;
            yk = bf(y.x); yv = bf(y.y);
            float2 ss = simd_sum(float2(yk * yk, yv * yv));
            if (simd_is_first()) { partK[sg] = ss.x; partV[sg] = ss.y; }
        }
    } else if (tid < 256) {
        uint sgL = sg - 4;
        for (uint h = 0; h < 3; h++) {
            uint head = 3 * kv + h, qc = head * 128 + qi;
            float x = qraw[qc] * widen(qscale[qc]);
            qrawv[h] = x;
            float sq = simd_sum(x * x);
            if (simd_is_first()) partQ[h][sgL] = sq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        if (needKV) {
            float sK = partK[0] + partK[1] + partK[2] + partK[3];
            float sV = partV[0] + partV[1] + partV[2] + partV[3];
            float kc = bf(yk * clip_gain(sK, QK_LIMIT));
            float vc = bf(yv * (1.0f / sqrt(sV / 128 + EPS)));
            kcur[tid] = kc;
            vcur[tid] = vc;
            if (writeKV) {
                K[pos * 1024 + c] = bf_bits(yk * clip_gain(sK, QK_LIMIT));
                V[pos * 1024 + c] = bf_bits(yv * (1.0f / sqrt(sV / 128 + EPS)));
            }
        }
    } else if (tid < 256) {
        for (uint h = 0; h < 3; h++) {
            uint head = 3 * kv + h, qc = head * 128 + qi;
            float sQ = partQ[h][0] + partQ[h][1] + partQ[h][2] + partQ[h][3];
            float qv = bf(qrawv[h] * clip_gain(sQ, QK_LIMIT));
            float val = a.tau > 0 ? bf(qv * a.tau) : qv;
            qcur[h][qi] = val;
            if (writeKV) qout[qc] = val;
        }
    }
    if (needBias) {
        uint activeDist = min(pos, 1023u);
        if (tid <= activeDist) {
            for (uint h = 0; h < 3; h++) {
                uint head = 3 * kv + h;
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
                for (uint dist = tid; dist <= activeDist; dist += Team * 32) {
                    float bb = 0;
                    #pragma clang loop unroll(full)
                    for (uint d = 0; d < 16; d++) bb = fma(r[d], widen(proj[d * 1024 + dist]), bb);
                    biasS[h][dist] = bf(bb);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // ---- phase 2: scores for the 3 query heads over this block ----
    float4 qv0 = float4(qcur[0][lane * 4], qcur[0][lane * 4 + 1], qcur[0][lane * 4 + 2], qcur[0][lane * 4 + 3]);
    float4 qv1 = float4(qcur[1][lane * 4], qcur[1][lane * 4 + 1], qcur[1][lane * 4 + 2], qcur[1][lane * 4 + 3]);
    float4 qv2 = float4(qcur[2][lane * 4], qcur[2][lane * 4 + 1], qcur[2][lane * 4 + 2], qcur[2][lane * 4 + 3]);
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    uint j = blockStart + sg;
    #pragma clang loop unroll_count(4)
    for (; j + 1024 <= pos && j < loopEnd; j += Team) {
        float4 kf = widen(*(device const ushort4 *)(K + j * 1024 + kvbase + lane * 4));
        float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f);
        float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f);
        float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f);
        if (lane == 0) {
            scoreOut[h0 * a.cap + j] = s0;
            scoreOut[h1 * a.cap + j] = s1;
            scoreOut[h2 * a.cap + j] = s2;
        }
        top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
    }
    #pragma clang loop unroll_count(4)
    for (; j < loopEnd; j += Team) {
        float4 kf = widen(*(device const ushort4 *)(K + j * 1024 + kvbase + lane * 4));
        uint dist = pos - j;
        float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + biasS[0][dist];
        float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + biasS[1][dist];
        float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + biasS[2][dist];
        if (lane == 0) {
            scoreOut[h0 * a.cap + j] = s0;
            scoreOut[h1 * a.cap + j] = s1;
            scoreOut[h2 * a.cap + j] = s2;
        }
        top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
    }
    if (hasNewest && sg == (pos - blockStart) % Team) {
        float4 kf = float4(kcur[lane * 4], kcur[lane * 4 + 1], kcur[lane * 4 + 2], kcur[lane * 4 + 3]);
        float s0 = simd_sum(dot(qv0, kf)) / sqrt(128.0f) + biasS[0][0];
        float s1 = simd_sum(dot(qv1, kf)) / sqrt(128.0f) + biasS[1][0];
        float s2 = simd_sum(dot(qv2, kf)) / sqrt(128.0f) + biasS[2][0];
        if (lane == 0) {
            scoreOut[h0 * a.cap + pos] = s0;
            scoreOut[h1 * a.cap + pos] = s1;
            scoreOut[h2 * a.cap + pos] = s2;
        }
        top0 = max(top0, s0); top1 = max(top1, s1); top2 = max(top2, s2);
    }
    if (lane == 0) { tops[0][sg] = top0; tops[1][sg] = top1; tops[2][sg] = top2; }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    // All scores feed the maximum. Only the original eight chains sum values.
    if (sg < 8) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < Team; i++) {
            top0 = max(top0, tops[0][i]); top1 = max(top1, tops[1][i]); top2 = max(top2, tops[2][i]);
        }
        // ---- phase 3: values and z over this block ----
        float z0 = 0, z1 = 0, z2 = 0;
        float4 acc0 = 0, acc1 = 0, acc2 = 0;
        j = blockStart + sg;
        #pragma clang loop unroll_count(4)
        for (; j < loopEnd; j += 8) {
            float4 vf = widen(*(device const ushort4 *)(V + j * 1024 + kvbase + lane * 4));
            float e0 = exp(scoreOut[h0 * a.cap + j] - top0);
            float e1 = exp(scoreOut[h1 * a.cap + j] - top1);
            float e2 = exp(scoreOut[h2 * a.cap + j] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0);
            acc1 = fma(float4(e1), vf, acc1);
            acc2 = fma(float4(e2), vf, acc2);
        }
        if (hasNewest && sg == (pos - blockStart) % 8) {
            float4 vf = float4(vcur[lane * 4], vcur[lane * 4 + 1], vcur[lane * 4 + 2], vcur[lane * 4 + 3]);
            float e0 = exp(scoreOut[h0 * a.cap + pos] - top0);
            float e1 = exp(scoreOut[h1 * a.cap + pos] - top1);
            float e2 = exp(scoreOut[h2 * a.cap + pos] - top2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0);
            acc1 = fma(float4(e1), vf, acc1);
            acc2 = fma(float4(e2), vf, acc2);
        }
        if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
        accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float z0 = 0, z1 = 0, z2 = 0;
    float4 acc0 = 0, acc1 = 0, acc2 = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; i++) {
        z0 += zs[0][i]; z1 += zs[1][i]; z2 += zs[2][i];
        acc0 += accs[0][i][lane]; acc1 += accs[1][i][lane]; acc2 += accs[2][i][lane];
    }
    if (lane == 0) {
        ptop[h0 * blocks + b] = top0; ptop[h1 * blocks + b] = top1; ptop[h2 * blocks + b] = top2;
        pz[h0 * blocks + b] = z0; pz[h1 * blocks + b] = z1; pz[h2 * blocks + b] = z2;
    }
    pacc[(h0 * blocks + b) * 32 + lane] = acc0;
    pacc[(h1 * blocks + b) * 32 + lane] = acc1;
    pacc[(h2 * blocks + b) * 32 + lane] = acc2;
}

#define ATTENTION_BLOCKS(NAME, TEAM) \
template [[host_name(NAME)]] kernel void attention_blocks<TEAM>( \
    device const float *, device const float *, device float *, device float *, \
    device const ushort *, device const ushort *, device const float *, device const float *, \
    device ushort *, device ushort *, device const float *, device const float *, \
    device const ushort *, device const ushort *, device const ushort *, device const float *, \
    device const float4 *, device float4 *, device float *, device float *, \
    device float *, device float *, device float4 *, constant GlobalBlockArgs &, uint, uint, uint, uint);
ATTENTION_BLOCKS("attention_blocks", 8)
ATTENTION_BLOCKS("attention_blocks_wide", 32)
#undef ATTENTION_BLOCKS

kernel void attention_join(device const float *ptop [[buffer(0)]], device const float *pz [[buffer(1)]],
                              device const float4 *pacc [[buffer(2)]], device const float *sink [[buffer(3)]],
                              device const float4 *gate [[buffer(4)]], device float4 *out [[buffer(5)]],
                              constant uint &blocks [[buffer(6)]],
                              uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float top = -INFINITY;
    for (uint b = 0; b < blocks; b++) top = max(top, ptop[head * blocks + b]);
    float z = 0;
    float4 acc = float4(0.0f);
    for (uint b = 0; b < blocks; b++) {
        float f = exp(ptop[head * blocks + b] - top);
        z = fma(pz[head * blocks + b], f, z);
        acc = fma(pacc[(head * blocks + b) * 32 + lane], float4(f), acc);
    }
    float open = sigmoid(top + log(z) - sink[head]);
    float4 g = gate[head * 32 + lane], o = acc / z * open;
    out[head * 32 + lane] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                                   bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}
