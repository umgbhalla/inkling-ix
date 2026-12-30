// (L7-L19) attention_chunk for steps of a few tokens, one threadgroup per token and key head. With no more groups than GPU
// cores a step waits for one group, so the group shares its work among more threads: 24 SIMD groups score the rows of
// three query heads, then each adds up one of the eight chains of one head. The scores, the chains and the order in which
// the chains are added are those of attention_chunk, and so are the bits.
#include "common.h"

struct AttnChunkArgs { uint pos, stride, cap, window; };
constant uint HEADS = 3, TEAM = 24;

template <bool Global>
kernel void attention_team(device const float4 *q [[buffer(0)]], device const ushort4 *K [[buffer(1)]],
                           device const ushort4 *V [[buffer(2)]], device const float *bias [[buffer(3)]],
                           device const float *sink [[buffer(4)]], device const float4 *gate [[buffer(5)]],
                           device float *score [[buffer(6)]], device float4 *out [[buffer(7)]],
                           constant AttnChunkArgs &a [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint kv = group % 8, h0 = 3 * kv, t = group / 8, off = t * a.stride, pos = a.pos + t;
    uint head = sg / 8, mine = h0 + head, part = sg % 8;
    uint first = !Global && pos + 1 > a.window ? pos + 1 - a.window : 0;
    threadgroup float tops[HEADS][TEAM], blockTop[HEADS][128], local[HEADS][Global ? 1 : 1024];
    threadgroup float zs[HEADS][8];
    threadgroup float4 accs[HEADS][8][32];
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv[HEADS];
    UNROLL for (uint m = 0; m < HEADS; m++) qv[m] = q[off / 4 + (h0 + m) * 32 + lane];

    float all = -INFINITY;  // the maximum of this SIMD group's own head over all blocks
    for (uint begin = first, b = 0; begin <= pos; begin += BLOCK_ROWS, b++) {
        uint end = Global ? min(pos + 1, begin + BLOCK_ROWS) : pos + 1, j = begin + sg;
        float top[HEADS];
        UNROLL for (uint m = 0; m < HEADS; m++) top[m] = -INFINITY;
        if (Global) {
            #pragma clang loop unroll_count(4)
            for (; j < end && j + 1024 <= pos; j += TEAM) {
                float4 k = widen(K[(j * 8 + kv) * 32 + lane]);
                float s[HEADS];
                UNROLL for (uint m = 0; m < HEADS; m++) s[m] = simd_sum(dot(qv[m], k)) / sqrt(128.0f);
                if (lane == 0) UNROLL for (uint m = 0; m < HEADS; m++) sp[(h0 + m) * a.cap + j] = s[m];
                UNROLL for (uint m = 0; m < HEADS; m++) top[m] = max(top[m], s[m]);
            }
        }
        uint row = Global ? j : j % RING;
        #pragma clang loop unroll_count(4)
        for (; j < end; j += TEAM) {
            float4 k = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s[HEADS];
            UNROLL for (uint m = 0; m < HEADS; m++) s[m] = simd_sum(dot(qv[m], k)) / sqrt(128.0f);
            UNROLL for (uint m = 0; m < HEADS; m++) s[m] = s[m] + bp[(h0 + m) * 1024 + dist];
            if (lane == 0) UNROLL for (uint m = 0; m < HEADS; m++) {
                if (Global) sp[(h0 + m) * a.cap + j] = s[m]; else local[m][j - first] = s[m];
            }
            UNROLL for (uint m = 0; m < HEADS; m++) top[m] = max(top[m], s[m]);
            row += TEAM;
            if (!Global && row >= RING) row -= RING;
        }
        if (lane == 0) UNROLL for (uint m = 0; m < HEADS; m++) tops[m][sg] = top[m];
        threadgroup_barrier(mem_flags::mem_threadgroup | (Global ? mem_flags::mem_device : mem_flags::mem_none));
        float best = -INFINITY;
        for (uint i = 0; i < TEAM; i++) best = max(best, tops[head][i]);
        if (part == 0 && lane == 0) blockTop[head][b] = best;
        all = max(all, best);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float zsum = 0;
    float4 asum = 0;
    for (uint begin = first, b = 0; begin <= pos; begin += BLOCK_ROWS, b++) {
        uint end = Global ? min(pos + 1, begin + BLOCK_ROWS) : pos + 1, row = Global ? begin + part : (begin + part) % RING;
        float top = blockTop[head][b], z = 0;
        float4 acc = 0;
        #pragma clang loop unroll_count(4)
        for (uint j = begin + part; j < end; j += 8) {
            float4 v = widen(V[(row * 8 + kv) * 32 + lane]);
            float e = exp((Global ? sp[mine * a.cap + j] : local[head][j - first]) - top);
            z += e;
            acc = fma(float4(e), v, acc);
            row += 8;
            if (!Global && row >= RING) row -= RING;
        }
        if (lane == 0) zs[head][part] = z;
        accs[head][part][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0) {
            float zb = 0, f = exp(top - all);
            float4 ab = 0;
            for (uint i = 0; i < 8; i++) { zb += zs[head][i]; ab += accs[head][i][lane]; }
            zsum = fma(zb, f, zsum);
            asum = fma(ab, float4(f), asum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part != 0) return;
    float open = sigmoid(all + log(zsum) - sink[off + mine]);
    float4 g = gate[off / 4 + mine * 32 + lane], o = divide(asum, zsum, 1.0f / zsum) * open;
    out[off / 4 + mine * 32 + lane] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                                             bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}

template [[host_name("attention_team_local")]] kernel void attention_team<false>(
    device const float4 *, device const ushort4 *, device const ushort4 *, device const float *, device const float *,
    device const float4 *, device float *, device float4 *, constant AttnChunkArgs &, uint, uint, uint);
template [[host_name("attention_team_global")]] kernel void attention_team<true>(
    device const float4 *, device const ushort4 *, device const ushort4 *, device const float *, device const float *,
    device const float4 *, device float *, device float4 *, constant AttnChunkArgs &, uint, uint, uint);
