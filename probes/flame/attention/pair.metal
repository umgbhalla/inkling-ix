// attention_chunk for steps of 6 to 8 tokens: one threadgroup serves one key head of two neighbouring tokens.
// Both read the same rows, so every key and value is loaded once for six query heads, and 8 tokens need 32 groups, not 64.
// A SIMD group owns rows of one residue modulo 8. For each token that is one of its eight chains, in the old order.
#include "common.h"

struct AttnChunkArgs { uint pos, stride, cap, window; };
struct PairArgs { AttnChunkArgs a; uint tokens; };

template <bool Global, uint Team>
kernel void attention_two(device const float4 *q [[buffer(0)]], device const ushort4 *K [[buffer(1)]],
                          device const ushort4 *V [[buffer(2)]], device const float *bias [[buffer(3)]],
                          device const float *sink [[buffer(4)]], device const float4 *gate [[buffer(5)]],
                          device float *score [[buffer(6)]], device float4 *out [[buffer(7)]],
                          constant PairArgs &args [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant AttnChunkArgs &a = args.a;
    uint kv = group % 8, h0 = 3 * kv, t0 = group / 8 * 2, head = sg / 8, res = sg % 8;
    uint count = min(2u, args.tokens - t0);
    uint pos[2] = {a.pos + t0, a.pos + t0 + count - 1};  // an odd last token is alone and counts once
    uint first[2], off[2] = {t0 * a.stride, (t0 + count - 1) * a.stride};
    UNROLL for (uint u = 0; u < 2; u++) first[u] = !Global && pos[u] + 1 > a.window ? pos[u] + 1 - a.window : 0;
    bool two = count == 2;
    threadgroup float tops[2][3][Team], blockTop[2][3][128], zs[2][3][8];
    threadgroup float4 accs[2][3][8][32];
    float4 qv[2][3];
    UNROLL for (uint u = 0; u < 2; u++) UNROLL for (uint m = 0; m < 3; m++) qv[u][m] = q[off[u] / 4 + (h0 + m) * 32 + lane];

    float all[2] = {-INFINITY, -INFINITY};
    uint base = first[0], last = pos[1];
    for (uint begin = base, b = 0; begin <= last; begin += BLOCK_ROWS, b++) {
        uint end = Global ? min(last + 1, begin + BLOCK_ROWS) : last + 1, j = begin + sg;
        float top[2][3];
        UNROLL for (uint u = 0; u < 2; u++) UNROLL for (uint m = 0; m < 3; m++) top[u][m] = -INFINITY;
        uint row = Global ? j : j % RING;
        #pragma clang loop unroll_count(2)
        for (; j < end; j += Team) {
            float4 k = widen(K[(row * 8 + kv) * 32 + lane]);
            UNROLL for (uint u = 0; u < 2; u++) {
                bool valid = j >= first[u] && j <= pos[u] && (u == 0 || two);
                uint dist = pos[u] - j;
                UNROLL for (uint m = 0; m < 3; m++) {
                    float s = simd_sum(dot(qv[u][m], k)) / sqrt(128.0f);
                    if (!valid) continue;
                    if (dist < 1024) s = s + bias[off[u] + (h0 + m) * 1024 + dist];
                    if (lane == 0) score[off[u] + (h0 + m) * a.cap + (j - base)] = s;
                    top[u][m] = max(top[u][m], s);
                }
            }
            row += Team;
            if (!Global && row >= RING) row -= RING;
        }
        if (lane == 0) UNROLL for (uint u = 0; u < 2; u++) UNROLL for (uint m = 0; m < 3; m++) tops[u][m][sg] = top[u][m];
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (head < 3) UNROLL for (uint u = 0; u < 2; u++) {
            float best = -INFINITY;
            for (uint i = 0; i < Team; i++) best = max(best, tops[u][head][i]);
            if (res == 0 && lane == 0) blockTop[u][head][b] = best;
            all[u] = max(all[u], best);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float zsum[2] = {0, 0};
    float4 asum[2] = {0, 0};
    uint mine = h0 + head;
    for (uint begin = base, b = 0; begin <= last; begin += BLOCK_ROWS, b++) {
        uint end = Global ? min(last + 1, begin + BLOCK_ROWS) : last + 1, row = Global ? begin + res : (begin + res) % RING;
        float top[2] = {head < 3 ? blockTop[0][head][b] : 0, head < 3 ? blockTop[1][head][b] : 0}, z[2] = {0, 0};
        float4 acc[2] = {0, 0};
        #pragma clang loop unroll_count(4)
        for (uint j = begin + res; head < 3 && j < end; j += 8) {
            float4 v = widen(V[(row * 8 + kv) * 32 + lane]);
            UNROLL for (uint u = 0; u < 2; u++) if (j >= first[u] && j <= pos[u] && (u == 0 || two)) {
                float e = exp(score[off[u] + mine * a.cap + (j - base)] - top[u]);
                z[u] += e;
                acc[u] = fma(float4(e), v, acc[u]);
            }
            row += 8;
            if (!Global && row >= RING) row -= RING;
        }
        if (head < 3) UNROLL for (uint u = 0; u < 2; u++) {
            uint chain = (base + res - first[u]) % 8;  // the window of the second token may start one row later
            if (lane == 0) zs[u][head][chain] = z[u];
            accs[u][head][chain][lane] = acc[u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (head < 3 && res < 2) {  // one SIMD group joins the chains of each token
            uint u = res;
            float zb = 0, f = exp(blockTop[u][head][b] - all[u]);
            float4 ab = 0;
            for (uint i = 0; i < 8; i++) { zb += zs[u][head][i]; ab += accs[u][head][i][lane]; }
            zsum[u] = fma(zb, f, zsum[u]);
            asum[u] = fma(ab, float4(f), asum[u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (head >= 3 || res >= count) return;
    uint u = res, at = off[u] / 4 + mine * 32 + lane;
    float open = sigmoid(all[u] + log(zsum[u]) - sink[off[u] + mine]);
    float4 g = gate[at], o = asum[u] / zsum[u] * open;
    out[at] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)), bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}
#define TWO(NAME, GLOBAL, TEAM) template [[host_name(NAME)]] kernel void attention_two<GLOBAL, TEAM>( \
    device const float4 *, device const ushort4 *, device const ushort4 *, device const float *, device const float *, \
    device const float4 *, device float *, device float4 *, constant PairArgs &, uint, uint, uint);
TWO("two_local_24", false, 24)
TWO("two_global_24", true, 24)
TWO("two_local_32", false, 32)
TWO("two_global_32", true, 32)
