// Lab-only local twins of attention_team<false> for check steps. Same arithmetic,
// same score and chain order, same bits. The local window is 1024 rows, shorter
// than BLOCK_ROWS (4096), so every local visit is exactly one block.
#include "common.h"

struct AttnChunkArgs { uint pos, stride, cap, window; };
constant uint HEADS = 3, TEAM = 24;

// team-trim: keep each thread's block maximum in a register. The two trailing
// barriers in attention_team<false> only publish blockTop/join results for a
// following block or loop iteration, so a single-block local visit needs only
// the two barriers that order tops and zs/accs.
kernel void attention_team_local_trim(device const float4 *q [[buffer(0)]],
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
    uint kv = group % 8, h0 = 3 * kv, t = group / 8, off = t * a.stride, pos = a.pos + t;
    uint head = sg / 8, mine = h0 + head, part = sg % 8;
    uint first = pos + 1 > a.window ? pos + 1 - a.window : 0;
    threadgroup float tops[HEADS][TEAM], local[HEADS][1024];
    threadgroup float zs[HEADS][8];
    threadgroup float4 accs[HEADS][8][32];
    device const float *bp = bias + off;
    float4 qv[HEADS];
    UNROLL for (uint m = 0; m < HEADS; m++) qv[m] = q[off / 4 + (h0 + m) * 32 + lane];

    uint end = pos + 1, j = first + sg;
    float top[HEADS];
    UNROLL for (uint m = 0; m < HEADS; m++) top[m] = -INFINITY;
    uint row = j % RING;
    #pragma clang loop unroll_count(4)
    for (; j < end; j += TEAM) {
        float4 k = widen(K[(row * 8 + kv) * 32 + lane]);
        uint dist = pos - j;
        float s[HEADS];
        UNROLL for (uint m = 0; m < HEADS; m++) s[m] = simd_sum(dot(qv[m], k)) / sqrt(128.0f);
        UNROLL for (uint m = 0; m < HEADS; m++) s[m] = s[m] + bp[(h0 + m) * 1024 + dist];
        if (lane == 0) UNROLL for (uint m = 0; m < HEADS; m++) local[m][j - first] = s[m];
        UNROLL for (uint m = 0; m < HEADS; m++) top[m] = max(top[m], s[m]);
        row += TEAM;
        if (row >= RING) row -= RING;
    }
    if (lane == 0) UNROLL for (uint m = 0; m < HEADS; m++) tops[m][sg] = top[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = -INFINITY;
    for (uint i = 0; i < TEAM; i++) best = max(best, tops[head][i]);
    float all = best;

    float zsum = 0;
    float4 asum = 0;
    uint jv = first + part;
    row = jv % RING;
    float z = 0;
    float4 acc = 0;
    #pragma clang loop unroll_count(4)
    for (; jv < end; jv += 8) {
        float4 v = widen(V[(row * 8 + kv) * 32 + lane]);
        float e = exp(local[head][jv - first] - best);
        z += e;
        acc = fma(float4(e), v, acc);
        row += 8;
        if (row >= RING) row -= RING;
    }
    if (lane == 0) zs[head][part] = z;
    accs[head][part][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
        float zb = 0, f = exp(best - all);
        float4 ab = 0;
        for (uint i = 0; i < 8; i++) { zb += zs[head][i]; ab += accs[head][i][lane]; }
        zsum = fma(zb, f, zsum);
        asum = fma(ab, float4(f), asum);
    }
    if (part != 0) return;
    float open = sigmoid(all + log(zsum) - sink[off + mine]);
    float4 g = gate[off / 4 + mine * 32 + lane], o = asum / zsum * open;
    out[off / 4 + mine * 32 + lane] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                                             bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}

// team-top: compute the block maximum only in the three part-0 SIMD groups
// (one per head), publish it through one threadgroup float, and remove the
// trailing join barrier of the single local block. Same sequential max order.
kernel void attention_team_local_top(device const float4 *q [[buffer(0)]],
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
    uint kv = group % 8, h0 = 3 * kv, t = group / 8, off = t * a.stride, pos = a.pos + t;
    uint head = sg / 8, mine = h0 + head, part = sg % 8;
    uint first = pos + 1 > a.window ? pos + 1 - a.window : 0;
    threadgroup float tops[HEADS][TEAM], local[HEADS][1024];
    threadgroup float blockTop[HEADS];
    threadgroup float zs[HEADS][8];
    threadgroup float4 accs[HEADS][8][32];
    device const float *bp = bias + off;
    float4 qv[HEADS];
    UNROLL for (uint m = 0; m < HEADS; m++) qv[m] = q[off / 4 + (h0 + m) * 32 + lane];

    uint end = pos + 1, j = first + sg;
    float top[HEADS];
    UNROLL for (uint m = 0; m < HEADS; m++) top[m] = -INFINITY;
    uint row = j % RING;
    #pragma clang loop unroll_count(4)
    for (; j < end; j += TEAM) {
        float4 k = widen(K[(row * 8 + kv) * 32 + lane]);
        uint dist = pos - j;
        float s[HEADS];
        UNROLL for (uint m = 0; m < HEADS; m++) s[m] = simd_sum(dot(qv[m], k)) / sqrt(128.0f);
        UNROLL for (uint m = 0; m < HEADS; m++) s[m] = s[m] + bp[(h0 + m) * 1024 + dist];
        if (lane == 0) UNROLL for (uint m = 0; m < HEADS; m++) local[m][j - first] = s[m];
        UNROLL for (uint m = 0; m < HEADS; m++) top[m] = max(top[m], s[m]);
        row += TEAM;
        if (row >= RING) row -= RING;
    }
    if (lane == 0) UNROLL for (uint m = 0; m < HEADS; m++) tops[m][sg] = top[m];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float all = -INFINITY;
    if (part == 0) {
        float mineTop = -INFINITY;
        for (uint i = 0; i < TEAM; i++) mineTop = max(mineTop, tops[head][i]);
        if (lane == 0) blockTop[head] = mineTop;
        all = mineTop;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = blockTop[head];

    float zsum = 0;
    float4 asum = 0;
    uint jv = first + part;
    row = jv % RING;
    float z = 0;
    float4 acc = 0;
    #pragma clang loop unroll_count(4)
    for (; jv < end; jv += 8) {
        float4 v = widen(V[(row * 8 + kv) * 32 + lane]);
        float e = exp(local[head][jv - first] - best);
        z += e;
        acc = fma(float4(e), v, acc);
        row += 8;
        if (row >= RING) row -= RING;
    }
    if (lane == 0) zs[head][part] = z;
    accs[head][part][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
        float zb = 0, f = exp(best - all);
        float4 ab = 0;
        for (uint i = 0; i < 8; i++) { zb += zs[head][i]; ab += accs[head][i][lane]; }
        zsum = fma(zb, f, zsum);
        asum = fma(ab, float4(f), asum);
    }
    if (part != 0) return;
    float open = sigmoid(all + log(zsum) - sink[off + mine]);
    float4 g = gate[off / 4 + mine * 32 + lane], o = asum / zsum * open;
    out[off / 4 + mine * 32 + lane] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                                             bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}
