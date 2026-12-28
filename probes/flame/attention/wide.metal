// attention_chunk for steps of a few tokens. A few tokens fill the GPU with few threadgroups, so the time of the step is the
// time of one group. Here 24 SIMD groups share the scores of three heads, then each sums one of the eight chains of one head.
// Every score, every chain and the order of the chains are those of attention_chunk, so the bits are too.
#include "common.h"

struct AttnChunkArgs { uint pos, stride, cap, window; };
// Heads: query heads of one threadgroup (3 share their keys and values). Team: SIMD groups that score rows, at least 8 per head.
template <bool Global, uint Heads, uint Team>
kernel void attention_team(device const float4 *q [[buffer(0)]], device const ushort4 *K [[buffer(1)]],
                           device const ushort4 *V [[buffer(2)]], device const float *bias [[buffer(3)]],
                           device const float *sink [[buffer(4)]], device const float4 *gate [[buffer(5)]],
                           device float *score [[buffer(6)]], device float4 *out [[buffer(7)]],
                           constant AttnChunkArgs &a [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint Groups = 24 / Heads;
    uint h0 = group % Groups * Heads, kv = h0 / 3, t = group / Groups, off = t * a.stride, pos = a.pos + t;
    uint head = sg / 8, mine = h0 + head, part = sg % 8;
    bool sums = head < Heads;  // the other SIMD groups only score
    uint first = !Global && pos + 1 > a.window ? pos + 1 - a.window : 0;
    threadgroup float tops[Heads][Team], blockTop[Heads][128], local[Heads][Global ? 1 : 1024];
    threadgroup float zs[Heads][8];
    threadgroup float4 accs[Heads][8][32];
    device const float *bp = bias + off;
    device float *sp = score + off;
    float4 qv[Heads];
    UNROLL for (uint m = 0; m < Heads; m++) qv[m] = q[off / 4 + (h0 + m) * 32 + lane];

    float all = -INFINITY;  // the maximum of this SIMD group's own head over all blocks
    for (uint begin = first, b = 0; begin <= pos; begin += BLOCK_ROWS, b++) {
        uint end = Global ? min(pos + 1, begin + BLOCK_ROWS) : pos + 1, j = begin + sg;
        float top[Heads];
        UNROLL for (uint m = 0; m < Heads; m++) top[m] = -INFINITY;
        if (Global) {
            #pragma clang loop unroll_count(4)
            for (; j < end && j + 1024 <= pos; j += Team) {
                float4 k = widen(K[(j * 8 + kv) * 32 + lane]);
                float s[Heads];
                UNROLL for (uint m = 0; m < Heads; m++) s[m] = simd_sum(dot(qv[m], k)) / sqrt(128.0f);
                if (lane == 0) UNROLL for (uint m = 0; m < Heads; m++) sp[(h0 + m) * a.cap + j] = s[m];
                UNROLL for (uint m = 0; m < Heads; m++) top[m] = max(top[m], s[m]);
            }
        }
        uint row = Global ? j : j % RING;
        #pragma clang loop unroll_count(4)
        for (; j < end; j += Team) {
            float4 k = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s[Heads];
            UNROLL for (uint m = 0; m < Heads; m++) s[m] = simd_sum(dot(qv[m], k)) / sqrt(128.0f);
            UNROLL for (uint m = 0; m < Heads; m++) s[m] = s[m] + bp[(h0 + m) * 1024 + dist];
            if (lane == 0) UNROLL for (uint m = 0; m < Heads; m++) {
                if (Global) sp[(h0 + m) * a.cap + j] = s[m]; else local[m][j - first] = s[m];
            }
            UNROLL for (uint m = 0; m < Heads; m++) top[m] = max(top[m], s[m]);
            row += Team;
            if (!Global && row >= RING) row -= RING;
        }
        if (lane == 0) UNROLL for (uint m = 0; m < Heads; m++) tops[m][sg] = top[m];
        threadgroup_barrier(mem_flags::mem_threadgroup | (Global ? mem_flags::mem_device : mem_flags::mem_none));
        if (sums) {
            float best = -INFINITY;
            for (uint i = 0; i < Team; i++) best = max(best, tops[head][i]);
            if (part == 0 && lane == 0) blockTop[head][b] = best;
            all = max(all, best);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float zsum = 0;
    float4 asum = 0;
    for (uint begin = first, b = 0; begin <= pos; begin += BLOCK_ROWS, b++) {
        uint end = Global ? min(pos + 1, begin + BLOCK_ROWS) : pos + 1, row = Global ? begin + part : (begin + part) % RING;
        float top = sums ? blockTop[head][b] : 0, z = 0;
        float4 acc = 0;
        #pragma clang loop unroll_count(4)
        for (uint j = begin + part; sums && j < end; j += 8) {
            float4 v = widen(V[(row * 8 + kv) * 32 + lane]);
            float e = exp((Global ? sp[mine * a.cap + j] : local[head][j - first]) - top);
            z += e;
            acc = fma(float4(e), v, acc);
            row += 8;
            if (!Global && row >= RING) row -= RING;
        }
        if (sums && lane == 0) zs[head][part] = z;
        if (sums) accs[head][part][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sums && part == 0) {
            float zb = 0, f = exp(top - all);
            float4 ab = 0;
            for (uint i = 0; i < 8; i++) { zb += zs[head][i]; ab += accs[head][i][lane]; }
            zsum = fma(zb, f, zsum);
            asum = fma(ab, float4(f), asum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!sums || part != 0) return;
    float open = sigmoid(all + log(zsum) - sink[off + mine]);
    float4 g = gate[off / 4 + mine * 32 + lane], o = asum / zsum * open;
    out[off / 4 + mine * 32 + lane] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                                             bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}

#define TEAM(NAME, GLOBAL, HEADS, SIZE) \
template [[host_name(NAME)]] kernel void attention_team<GLOBAL, HEADS, SIZE>( \
    device const float4 *, device const ushort4 *, device const ushort4 *, device const float *, device const float *, \
    device const float4 *, device float *, device float4 *, constant AttnChunkArgs &, uint, uint, uint);
TEAM("team_local_3_24", false, 3, 24)
TEAM("team_global_3_24", true, 3, 24)
TEAM("team_local_3_32", false, 3, 32)
TEAM("team_global_3_32", true, 3, 32)
TEAM("team_local_1_8", false, 1, 8)
TEAM("team_global_1_8", true, 1, 8)
TEAM("team_local_1_16", false, 1, 16)
TEAM("team_global_1_16", true, 1, 16)
