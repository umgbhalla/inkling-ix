// Lane B: matrix-unit attention-shaped probe (timing first; approximate window mask, no proof/loss).
// Blocks of Q queries of one KV head against 8-key blocks; fp32 Q x BF16 K, then fp32 P x BF16 V.
// C key chains are tied to absolute 8-key block index mod C.  256 tokens x 3 query heads per KV head.
#include "common.h"
struct AttnChunkArgs { uint pos, stride, cap, window; };
template <uint Q, uint C>
kernel void attn_mma(device const float4 *q [[buffer(0)]],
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
    constexpr uint QT = Q / 8;
    constexpr uint BLOCKS = 768 / Q;
    uint kv = group / BLOCKS, blk = group % BLOCKS;
    uint baseQid = blk * Q;
    uint tmin = baseQid / 3, tmax = (baseQid + Q - 1) / 3;
    uint posbase = a.pos;
    uint firstMin = posbase + tmin + 1 > 1024 ? posbase + tmin + 1 - 1024 : 0;
    uint lastMax = posbase + tmax;
    uint b0 = firstMin / 8, b1 = lastMax / 8;
    device const float *qf = (device const float *)q;
    device const bfloat *Kb = (device const bfloat *)K;
    device const bfloat *Vb = (device const bfloat *)V;
    threadgroup float qS[Q * 128];
    uint tid = sg * 32 + lane, tgn = C * 32;
    for (uint i = tid; i < Q * 128; i += tgn) {
        uint r = i / 128, d = i % 128;
        uint qid = baseQid + r, tok = qid / 3, head = 3 * kv + qid % 3;
        qS[i] = qf[tok * a.stride + head * 128 + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc[QT][16];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < QT; r++) {
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 16; c++) acc[r][c] = simdgroup_float8x8(0.0f);
    }
    uint rem = b0 % C;
    uint start = b0 + ((sg + C - rem) % C);
    for (uint b = start; b <= b1; b += C) {
        uint j0 = b * 8;
        uint row0 = j0 % RING;
        simdgroup_float8x8 s[QT];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < QT; r++) s[r] = simdgroup_float8x8(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 16; d++) {
            simdgroup_bfloat8x8 km;
            simdgroup_load(km, Kb + row0 * 1024 + kv * 128 + d * 8, 1024, ulong2(0), true);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < QT; r++) {
                simdgroup_float8x8 qm;
                simdgroup_load(qm, qS + r * 8 * 128 + d * 8, 128);
                simdgroup_multiply_accumulate(s[r], qm, km, s[r]);
            }
        }
        // Softmax weights: exp, approximate per-query window mask, key outside window weight 0.
        uint fakeTok = baseQid / 3 + ((lane + sg) % (tmax - tmin + 1));
        uint fa = posbase + fakeTok + 1 > 1024 ? posbase + fakeTok + 1 - 1024 : 0;
        uint fl = posbase + fakeTok;
        float msk = (j0 + 7 < fa || j0 > fl) ? 0.0f : 1.0f;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < QT; r++) {
            thread float2 &e = mine(s[r]);
            e.x = exp(e.x * 0.001f) * msk;
            e.y = exp(e.y * 0.001f) * msk;
        }
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 16; c++) {
            simdgroup_bfloat8x8 vm;
            simdgroup_load(vm, Vb + row0 * 1024 + kv * 128 + c * 8, 1024);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < QT; r++) simdgroup_multiply_accumulate(acc[r][c], s[r], vm, acc[r][c]);
        }
    }
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint r = 0; r < QT; r++) {
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 16; c++) {
            thread float2 &e = mine(acc[r][c]);
            sum += e.x + e.y;
        }
    }
    score[(group * C + sg) * 32 + lane] = sum;
}
#define INST(Q,C) template [[host_name("attn_mma_q" #Q "_c" #C)]] kernel void attn_mma<Q,C>( \
    device const float4 *, device const ushort4 *, device const ushort4 *, device const float *, \
    device const float *, device const float4 *, device float *, device float4 *, constant AttnChunkArgs &, uint, uint, uint);
INST(8,1) INST(8,2) INST(8,4) INST(8,8)
INST(16,1) INST(16,2) INST(16,4) INST(16,8)
INST(32,1) INST(32,2) INST(32,4) INST(32,8)
