// Attention for one new token: K/V conv and clip, Q and bias, then the 24 heads.
#include "common.h"

constant float QK_LIMIT = 22.627416997969522f, REL_LIMIT = 8.0f;

inline float clip_gain(float ss, float limit) { return min(1.0f, limit / (sqrt(ss) + EPS)); }

// (L7, L8, L11, L12) Keys and values of a whole chunk. One threadgroup per token and KV head, 128 threads.
// Earlier inputs come from the chunk itself, or from the ring for tokens before it. The ring is saved later.
struct KVArgs { uint pos, dynamic, stride; };
kernel void kv_store(device const float *kraw [[buffer(0)]], device const float *vraw [[buffer(1)]],
                     device const float *khist [[buffer(2)]], device const float *vhist [[buffer(3)]],
                     device const ushort *kw [[buffer(4)]], device const ushort *vw [[buffer(5)]],
                     device const float *ktap [[buffer(6)]], device const float *vtap [[buffer(7)]],
                     device ushort *K [[buffer(8)]], device ushort *V [[buffer(9)]],
                     constant KVArgs &a [[buffer(10)]], uint group [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint t = group / 8, head = group % 8, c = head * 128 + tid, pos = a.pos + t, at = t * a.stride;
    float2 now = float2(kraw[at + c], vraw[at + c]), acc = 0;
    if (!a.dynamic) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) {
            uint lag = 3 - i, old = ((pos - lag) % PAST) * H + c, in = at - lag * a.stride + c;
            float2 x = lag == 0 ? now : lag <= t ? float2(kraw[in], vraw[in]) : float2(khist[old], vhist[old]);
            float2 w = float2(widen(kw[c * 4 + i]), widen(vw[c * 4 + i]));
            acc = fma(w, x, acc);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; i++) {
            uint lag = i, old = ((pos - lag) % PAST) * H + c, in = at - lag * a.stride + c;
            float2 x = lag == 0 ? now : lag <= t ? float2(kraw[in], vraw[in]) : float2(khist[old], vhist[old]);
            float2 w = float2(widen(kw[lag * 1024 + c]) + ktap[at + head * 4 + lag],
                              widen(vw[lag * 1024 + c]) + vtap[at + head * 4 + lag]);
            acc = fma(w, x, acc);
        }
    }
    float2 y = a.dynamic ? by3(acc + now) : by_root5(acc + now);
    y = float2(bf(y.x), bf(y.y));
    threadgroup float2 part[4];
    float2 s = simd_sum(y * y);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = part[0] + part[1] + part[2] + part[3];
    uint row = (a.dynamic ? pos : pos % RING) * 1024 + c;
    K[row] = bf_bits(y.x * clip_gain(s.x, QK_LIMIT));
    V[row] = bf_bits(y.y * (1.0f / sqrt(s.y / 128 + EPS)));
}

// (L9, L10, L13, L14) One threadgroup per query head, 128 threads. Only distances up to pos exist.
struct QueryArgs { float tau; uint pos; };
inline void query_head(device const float *qraw, device const float *rel,
                       device const ushort *qscale, device const ushort *rscale, device const ushort *proj,
                       device float *q, device float *bias, QueryArgs a, uint head, uint tid, uint sg,
                       threadgroup float *part) {
    float tau = a.tau;
    uint c = head * 128 + tid;
    float x = qraw[c] * widen(qscale[c]);
    float s = simd_sum(x * x);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = part[0] + part[1] + part[2] + part[3];
    x = bf(x * clip_gain(s, QK_LIMIT));
    q[c] = tau > 0 ? bf(x * tau) : x;

    float r[16];
    s = 0;
    for (uint d = 0; d < 16; d++) { r[d] = rel[head * 16 + d] * widen(rscale[head * 16 + d]); s = fma(r[d], r[d], s); }
    float gain = clip_gain(s, REL_LIMIT);
    for (uint d = 0; d < 16; d++) { r[d] = bf(r[d] * gain); r[d] = tau > 0 ? bf(r[d] * tau) : r[d]; }
    #pragma clang loop unroll_count(2)
    for (uint dist = tid; dist <= min(a.pos, 1023u); dist += 128) {
        float b = 0;
        for (uint d = 0; d < 16; d++) b = fma(r[d], widen(proj[d * 1024 + dist]), b);
        bias[head * 1024 + dist] = bf(b);
    }
}

kernel void query(device const float *qraw [[buffer(0)]], device const float *rel [[buffer(1)]],
                  device const ushort *qscale [[buffer(2)]], device const ushort *rscale [[buffer(3)]],
                  device const ushort *proj [[buffer(4)]], device float *q [[buffer(5)]],
                  device float *bias [[buffer(6)]], constant QueryArgs &a [[buffer(7)]],
                  uint head [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[4];
    query_head(qraw, rel, qscale, rscale, proj, q, bias, a, head, tid, sg, part);
}

// Only scratch buffers advance between tokens. Keep the host-computed tau
// so positions beyond the scaling threshold use exactly the scalar inputs.
struct QueryChunkArgs { uint pos, stride; };
kernel void query_chunk(device const float *qraw [[buffer(0)]], device const float *rel [[buffer(1)]],
                        device const ushort *qscale [[buffer(2)]], device const ushort *rscale [[buffer(3)]],
                        device const ushort *proj [[buffer(4)]], device float *q [[buffer(5)]],
                        device float *bias [[buffer(6)]], constant QueryChunkArgs &a [[buffer(7)]],
                        constant float *tau [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint width [[threads_per_threadgroup]]) {
    // Every distance is computed alone, so any number of threads from 128 on gives the same bits.
    threadgroup float part[4];
    uint t = group / 24, head = group % 24, off = t * a.stride, c = head * 128 + tid, last = min(a.pos + t, 1023u);
    float scale = tau[t], x = 0;
    if (tid < 128) {
        x = qraw[off + c] * widen(qscale[c]);
        float s = simd_sum(x * x);
        if (simd_is_first()) part[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float s = part[0] + part[1] + part[2] + part[3];
        x = bf(x * clip_gain(s, QK_LIMIT));
        q[off + c] = scale > 0 ? bf(x * scale) : x;
    }
    float r[16], s = 0;
    UNROLL for (uint d = 0; d < 16; d++) {
        r[d] = rel[off + head * 16 + d] * widen(rscale[head * 16 + d]);
        s = fma(r[d], r[d], s);
    }
    float gain = clip_gain(s, REL_LIMIT);
    UNROLL for (uint d = 0; d < 16; d++) { r[d] = bf(r[d] * gain); r[d] = scale > 0 ? bf(r[d] * scale) : r[d]; }
    for (uint dist = tid; dist <= last; dist += width) {
        float b = 0;
        UNROLL for (uint d = 0; d < 16; d++) b = fma(r[d], widen(proj[d * 1024 + dist]), b);
        bias[off + head * 1024 + dist] = bf(b);
    }
}

// (L15-L17) One threadgroup per head, 8 simdgroups, each takes every 8th key.
struct AttnArgs { uint pos, first, cap, dynamic; };
inline void attend_head(device const float4 *q, device const ushort4 *K, device const ushort4 *V,
                        device const float *bias, device const float *sink, device const float4 *gate,
                        device float *score, device float4 *out, AttnArgs a, uint head, uint sg, uint lane,
                        threadgroup float *tops, threadgroup float *zs, threadgroup float4 (*accs)[32]) {
    uint kv = head / 3;
    float4 qv = q[head * 32 + lane];
    device float *mine = score + ulong(head) * a.cap;
    float top = -INFINITY;
    if (!a.dynamic) {
        uint row = (a.first + sg) % RING;
        #pragma clang loop unroll_count(8)
        for (uint j = a.first + sg; j <= a.pos; j += 8) {
            float s = by_root128(simd_sum(dot(qv, widen(K[(row * 8 + kv) * 32 + lane])))) + bias[head * 1024 + (a.pos - j)];
            if (lane == 0) mine[j - a.first] = s;
            top = max(top, s);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = a.first + sg;
        #pragma clang loop unroll_count(8)
        for (; j + 1024 <= a.pos; j += 8) {
            float s = by_root128(simd_sum(dot(qv, widen(K[(j * 8 + kv) * 32 + lane]))));
            if (lane == 0) mine[j - a.first] = s;
            top = max(top, s);
        }
        #pragma clang loop unroll_count(8)
        for (; j <= a.pos; j += 8) {
            float s = by_root128(simd_sum(dot(qv, widen(K[(j * 8 + kv) * 32 + lane])))) + bias[head * 1024 + (a.pos - j)];
            if (lane == 0) mine[j - a.first] = s;
            top = max(top, s);
        }
    }
    if (lane == 0) tops[sg] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) top = max(top, tops[i]);
    float z = 0;
    float4 acc = 0;
    if (!a.dynamic) {
        uint row = (a.first + sg) % RING;
        #pragma clang loop unroll_count(8)
        for (uint j = a.first + sg; j <= a.pos; j += 8) {
            float e = exp(mine[j - a.first] - top);
            z += e;
            acc = fma(float4(e), widen(V[(row * 8 + kv) * 32 + lane]), acc);
            row += 8;
            if (row >= RING) row -= RING;
        }
    } else {
        #pragma clang loop unroll_count(8)
        for (uint j = a.first + sg; j <= a.pos; j += 8) {
            float e = exp(mine[j - a.first] - top);
            z += e;
            acc = fma(float4(e), widen(V[(j * 8 + kv) * 32 + lane]), acc);
        }
    }
    if (lane == 0) zs[sg] = z;
    accs[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    z = 0;
    acc = 0;
    for (uint i = 0; i < 8; i++) { z += zs[i]; acc += accs[i][lane]; }
    float open = sigmoid(top + log(z) - sink[head]);
    float4 g = gate[head * 32 + lane], o = divide(acc, z, 1.0f / z) * open;
    out[head * 32 + lane] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                                   bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}

kernel void attention(device const float4 *q [[buffer(0)]], device const ushort4 *K [[buffer(1)]],
                      device const ushort4 *V [[buffer(2)]], device const float *bias [[buffer(3)]],
                      device const float *sink [[buffer(4)]], device const float4 *gate [[buffer(5)]],
                      device float *score [[buffer(6)]], device float4 *out [[buffer(7)]],
                      constant AttnArgs &a [[buffer(8)]], uint head [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tops[8], zs[8];
    threadgroup float4 accs[8][32];
    attend_head(q, K, V, bias, sink, gate, score, out, a, head, sg, lane, tops, zs, accs);
}

// All tokens share the same visit's caches. A zero window means global attention.
// One active group handles the three query heads that share a KV head.
// Long chunks launch only active groups. Keep the original pitch for short
// steps and for hosts that dispatch the original kernel by name.
struct AttnChunkArgs { uint pos, stride, cap, window; };
template <uint Pitch>
kernel void attention_chunk(device const float4 *q [[buffer(0)]],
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
    uint g = group % Pitch;
    if (g >= 8) return;
    uint t = group / Pitch, off = t * a.stride;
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
    // A block takes its own maximum and sums with it: eight chains, then the chains in order. The blocks are joined
    // in order (lean/spec/IxSpec/Blocks.lean), as attention_join does for one token. A local window is one block.
    threadgroup float blockTop[3][128];  // 524,288 positions
    float top0 = -INFINITY, top1 = -INFINITY, top2 = -INFINITY;
    for (uint begin = first, b = 0; begin <= pos; begin += BLOCK_ROWS, b++) {
        uint end = dyn ? min(pos + 1, begin + BLOCK_ROWS) : pos + 1, j = begin + sg;
        float t0 = -INFINITY, t1 = -INFINITY, t2 = -INFINITY;
        if (dyn) {
            #pragma clang loop unroll_count(6)
            for (; j < end && j + 1024 <= pos; j += 8) {
                float4 kf = widen(K[(j * 8 + kv) * 32 + lane]);
                float s0 = by_root128(simd_sum(dot(qv0, kf)));
                float s1 = by_root128(simd_sum(dot(qv1, kf)));
                float s2 = by_root128(simd_sum(dot(qv2, kf)));
                if (lane == 0) {
                    sp[h0 * a.cap + j] = s0;
                    sp[h1 * a.cap + j] = s1;
                    sp[h2 * a.cap + j] = s2;
                }
                t0 = max(t0, s0); t1 = max(t1, s1); t2 = max(t2, s2);
            }
        }
        uint row = dyn ? j : j % RING;
        #pragma clang loop unroll_count(6)
        for (; j < end; j += 8) {
            float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
            uint dist = pos - j;
            float s0 = by_root128(simd_sum(dot(qv0, kf))) + bp[h0 * 1024 + dist];
            float s1 = by_root128(simd_sum(dot(qv1, kf))) + bp[h1 * 1024 + dist];
            float s2 = by_root128(simd_sum(dot(qv2, kf))) + bp[h2 * 1024 + dist];
            if (lane == 0) {
                sp[h0 * a.cap + (j - first)] = s0;
                sp[h1 * a.cap + (j - first)] = s1;
                sp[h2 * a.cap + (j - first)] = s2;
            }
            t0 = max(t0, s0); t1 = max(t1, s1); t2 = max(t2, s2);
            row += 8;
            if (!dyn && row >= RING) row -= RING;
        }
        if (lane == 0) { tops[0][sg] = t0; tops[1][sg] = t1; tops[2][sg] = t2; }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        t0 = t1 = t2 = -INFINITY;
        for (uint i = 0; i < 8; i++) { t0 = max(t0, tops[0][i]); t1 = max(t1, tops[1][i]); t2 = max(t2, tops[2][i]); }
        if (sg == 0 && lane == 0) { blockTop[0][b] = t0; blockTop[1][b] = t1; blockTop[2][b] = t2; }
        top0 = max(top0, t0); top1 = max(top1, t1); top2 = max(top2, t2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float zsum[3] = {0, 0, 0};
    float4 asum[3] = {0, 0, 0};
    for (uint begin = first, b = 0; begin <= pos; begin += BLOCK_ROWS, b++) {
        uint end = dyn ? min(pos + 1, begin + BLOCK_ROWS) : pos + 1, row = dyn ? begin + sg : (begin + sg) % RING;
        float t0 = blockTop[0][b], t1 = blockTop[1][b], t2 = blockTop[2][b];
        float z0 = 0, z1 = 0, z2 = 0;
        float4 acc0 = 0, acc1 = 0, acc2 = 0;
        #pragma clang loop unroll_count(6)
        for (uint j = begin + sg; j < end; j += 8) {
            float4 vf = widen(V[(row * 8 + kv) * 32 + lane]);
            float e0 = exp(sp[h0 * a.cap + (j - first)] - t0);
            float e1 = exp(sp[h1 * a.cap + (j - first)] - t1);
            float e2 = exp(sp[h2 * a.cap + (j - first)] - t2);
            z0 += e0; z1 += e1; z2 += e2;
            acc0 = fma(float4(e0), vf, acc0); acc1 = fma(float4(e1), vf, acc1); acc2 = fma(float4(e2), vf, acc2);
            row += 8;
            if (!dyn && row >= RING) row -= RING;
        }
        if (lane == 0) { zs[0][sg] = z0; zs[1][sg] = z1; zs[2][sg] = z2; }
        accs[0][sg][lane] = acc0; accs[1][sg][lane] = acc1; accs[2][sg][lane] = acc2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) UNROLL for (uint m = 0; m < 3; m++) {
            float z = 0, f = exp(m == 0 ? t0 - top0 : m == 1 ? t1 - top1 : t2 - top2);
            float4 acc = 0;
            for (uint i = 0; i < 8; i++) { z += zs[m][i]; acc += accs[m][i][lane]; }
            zsum[m] = fma(z, f, zsum[m]);
            asum[m] = fma(acc, float4(f), asum[m]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg != 0) return;
    UNROLL for (uint m = 0; m < 3; m++) {
        uint h = h0 + m;
        float open = sigmoid((m == 0 ? top0 : m == 1 ? top1 : top2) + log(zsum[m]) - sink[off + h]);
        float4 g4 = gate[off / 4 + h * 32 + lane], o = divide(asum[m], zsum[m], 1.0f / zsum[m]) * open;
        out[off / 4 + h * 32 + lane] = float4(bf(o.x * sigmoid(g4.x)), bf(o.y * sigmoid(g4.y)),
                                              bf(o.z * sigmoid(g4.z)), bf(o.w * sigmoid(g4.w)));
    }
}

template [[host_name("attention_chunk")]] kernel void attention_chunk<24>(
    device const float4 *, device const ushort4 *, device const ushort4 *, device const float *,
    device const float *, device const float4 *, device float *, device float4 *, constant AttnChunkArgs &, uint, uint, uint);
template [[host_name("attention_chunk_compact")]] kernel void attention_chunk<8>(
    device const float4 *, device const ushort4 *, device const ushort4 *, device const float *,
    device const float *, device const float4 *, device float *, device float4 *, constant AttnChunkArgs &, uint, uint, uint);

// Fused attention-output projection (wo_ud, as gemv does it) + static short conv. Saves one barrier per visit.
struct WoConvArgs { uint cols, pos; };
kernel void wo_conv(device const ushort4 *W [[buffer(0)]], device const float4 *x [[buffer(1)]],
                    device float *hist [[buffer(2)]], device const ushort4 *w [[buffer(3)]],
                    device float *y [[buffer(4)]], constant WoConvArgs &a [[buffer(5)]],
                    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
    uint lane = tid % 16, c = group * 2 + tid / 16;
    threadgroup float part[32];
    part[tid] = dense_chain(W + ulong(c) * (a.cols / 4) + lane * 4, x + lane * 4, a.cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float s = 0;
        for (uint i = 0; i < 16; i++) s += part[tid + i];
        float now = bf(s);
        hist[(a.pos % PAST) * H + c] = now;
        float4 t = widen(w[c]);
        float dot = conv4(t, hist[((a.pos - 3) % PAST) * H + c], hist[((a.pos - 2) % PAST) * H + c],
                          hist[((a.pos - 1) % PAST) * H + c], now);
        y[c] = bf(by_root5(dot + now));
    }
}

// Fused kv_store + query + attention: 24 query-head threadgroups.
// Removes the kv_store/query->attention barrier and two kernel launches; arithmetic is
// kept identical to the separate kernels (same simd reduction order, bf rounding, shared scores).
struct AttentionAllArgs { uint pos, first, cap, dynamic; float tau; };
template <bool ApplyGate, uint Team>
kernel void attention_one(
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
    threadgroup float scoresS[1024];
    threadgroup float tops[Team], zs[8];
    threadgroup float4 accs[8][32];
    bool dyn = a.dynamic != 0;
    // Only local cache addresses wrap. The score order and distances use absolute positions.
    uint c = kvbase + tid;          // kv channel (tid<128)
    uint qi = tid & 127;
    uint qc = head * 128 + qi;      // query channel (tid 0..127 -> qi; 128..255 compute Q in parallel)
    float yk = 0, yv = 0, qrawv = 0;
    // ---- phase 1: KV (first 128 threads) and Q (second 128 threads) run in parallel ----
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
        float2 y = dyn ? by3(acc + now) : by_root5(acc + now);
        yk = bf(y.x); yv = bf(y.y);
        float2 ss = simd_sum(float2(yk * yk, yv * yv));
        if (simd_is_first()) { partK[sg] = ss.x; partV[sg] = ss.y; }
    } else if (tid < 256) {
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
    } else if (tid < 256) {
        float sQ = partQ[0] + partQ[1] + partQ[2] + partQ[3];
        float qv = bf(qrawv * clip_gain(sQ, QK_LIMIT));
        qcur[qi] = a.tau > 0 ? bf(qv * a.tau) : qv;
        qout[qc] = qcur[qi];
    }
    // rel/bias rows: only threads that own a distance <= min(pos,1023) need to compute r[16]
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
        for (uint dist = tid; dist <= activeDist; dist += Team * 32) {
            float b = 0;
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 16; d++) b = fma(r[d], widen(proj[d * 1024 + dist]), b);
            biasS[dist] = bf(b);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 qv4 = float4(qcur[lane * 4], qcur[lane * 4 + 1], qcur[lane * 4 + 2], qcur[lane * 4 + 3]);
    // ---- phase 2: scores (same two-pass softmax order as before, shared score buffer) ----
    float top = -INFINITY;
    uint newest = a.pos - a.first;
    if (!dyn) {
        uint row = (a.first + sg) % RING;
        #pragma clang loop unroll_count(4)
        for (uint j = a.first + sg; j < a.pos; j += Team) {
            float4 kf = widen(*(device const ushort4 *)(K + row * 1024 + kvbase + lane * 4));
            float s = by_root128(simd_sum(dot(qv4, kf))) + biasS[a.pos - j];
            if (lane == 0) scoresS[j - a.first] = s;
            top = max(top, s);
            row += Team;
            if (row >= RING) row -= RING;
        }
    } else {
        uint j = a.first + sg;
        #pragma clang loop unroll_count(4)
        for (; j + 1024 <= a.pos; j += Team) {
            float4 kf = widen(*(device const ushort4 *)(K + j * 1024 + kvbase + lane * 4));
            float s = by_root128(simd_sum(dot(qv4, kf)));
            if (lane == 0) scoreOut[head * a.cap + (j - a.first)] = s;
            top = max(top, s);
        }
        #pragma clang loop unroll_count(4)
        for (; j < a.pos; j += Team) {
            float4 kf = widen(*(device const ushort4 *)(K + j * 1024 + kvbase + lane * 4));
            float s = by_root128(simd_sum(dot(qv4, kf))) + biasS[a.pos - j];
            if (lane == 0) scoreOut[head * a.cap + (j - a.first)] = s;
            top = max(top, s);
        }
    }
    if (a.pos >= a.first && sg == newest % Team) {
        float4 kf = float4(kcur[lane * 4], kcur[lane * 4 + 1], kcur[lane * 4 + 2], kcur[lane * 4 + 3]);
        float s = by_root128(simd_sum(dot(qv4, kf))) + biasS[0];
        if (lane == 0) { if (!dyn) scoresS[a.pos - a.first] = s; else scoreOut[head * a.cap + (a.pos - a.first)] = s; }
        top = max(top, s);
    }
    if (lane == 0) tops[sg] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    // More groups can score rows, but changing the eight value chains changes rounding.
    if (sg < 8) {
        for (uint i = 0; i < Team; i++) top = max(top, tops[i]);
        float z = 0;
        float4 acc = float4(0.f);
        if (!dyn) {
            uint row = (a.first + sg) % RING;
            #pragma clang loop unroll_count(4)
            for (uint j = a.first + sg; j < a.pos; j += 8) {
                float e = exp(scoresS[j - a.first] - top);
                z += e;
                float4 vf = widen(*(device const ushort4 *)(V + row * 1024 + kvbase + lane * 4));
                acc = fma(float4(e), vf, acc);
                row += 8;
                if (row >= RING) row -= RING;
            }
        } else {
            #pragma clang loop unroll_count(4)
            for (uint j = a.first + sg; j < a.pos; j += 8) {
                float e = exp(scoreOut[head * a.cap + (j - a.first)] - top);
                z += e;
                float4 vf = widen(*(device const ushort4 *)(V + j * 1024 + kvbase + lane * 4));
                acc = fma(float4(e), vf, acc);
            }
        }
        if (a.pos >= a.first && sg == newest % 8) {
            float e = exp((dyn ? scoreOut[head * a.cap + (a.pos - a.first)] : scoresS[a.pos - a.first]) - top);
            z += e;
            float4 vf = float4(vcur[lane * 4], vcur[lane * 4 + 1], vcur[lane * 4 + 2], vcur[lane * 4 + 3]);
            acc = fma(float4(e), vf, acc);
        }
        if (lane == 0) zs[sg] = z;
        accs[sg][lane] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float z = 0;
    float4 acc = float4(0.f);
    for (uint i = 0; i < 8; i++) { z += zs[i]; acc += accs[i][lane]; }
    float open = sigmoid(top + log(z) - sink[head]);
    if (!ApplyGate) {
        out[head * 32 + lane] = divide(acc, z, 1.0f / z) * open;
        return;
    }
    float4 g = gate[head * 32 + lane], o = divide(acc, z, 1.0f / z) * open;
    out[head * 32 + lane] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                                   bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}

#define ATTENTION_ONE(NAME, GATE, TEAM) \
template [[host_name(NAME)]] kernel void attention_one<GATE, TEAM>( \
    device const float *, device const float *, device float *, device float *, \
    device const ushort *, device const ushort *, device const float *, device const float *, \
    device ushort *, device ushort *, device const float *, device const float *, \
    device const ushort *, device const ushort *, device const ushort *, device const float *, \
    device const float4 *, device float4 *, device float *, device float *, \
    constant AttentionAllArgs &, uint, uint, uint, uint);
ATTENTION_ONE("attention_all", true, 8)
ATTENTION_ONE("attention_ungated", false, 8)
ATTENTION_ONE("attention_all_wide", true, 32)
ATTENTION_ONE("attention_ungated_wide", false, 32)
#undef ATTENTION_ONE

// L17 [S]. The intermediate stays float4 until the original BF16 conversion.
kernel void apply_gate(device float4 *out [[buffer(0)]],
                       device const float4 *gate [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    float4 o = out[i], g = gate[i];
    out[i] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                    bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}
