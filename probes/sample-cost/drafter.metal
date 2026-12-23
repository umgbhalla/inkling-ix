// DFlash2 drafter: 7 guesses from one pass over 8 slots. Equations: ref/ixref/dflash2.py.
// Nothing here can change the output. The engine keeps a guess only when it equals its own greedy pick.
#include "common.h"

constant uint SLOTS = 8, FEATS = 512, ROWS = 4096, WINDOW = 2048, BUCKETS = 1024;  // see Drafter.swift

// Copy one of the four feature vectors of every token in a step into the feature ring.
struct KeepArgs { uint stride, width, pos, part; };
kernel void draft_keep(device const float *x [[buffer(0)]], device float *feats [[buffer(1)]],
                       constant KeepArgs &a [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    feats[((a.pos + at.y) % FEATS) * a.width + a.part * H + at.x] = x[at.y * a.stride + at.x];
}

// RMS norm and rotation of one 128-wide head. A lane holds dimensions 2l, 2l+1 and the ones 64 further on.
inline float4 turned(device const float *x, device const ushort *gain, uint pos, uint lane, float theta) {
    uint4 d = 2 * lane + uint4(0, 1, 64, 65);
    float4 v = float4(x[d.x], x[d.y], x[d.z], x[d.w]);
    v *= rsqrt(simd_sum(dot(v, v)) / 128 + EPS) * widen(ushort4(gain[d.x], gain[d.y], gain[d.z], gain[d.w]));
    float2 angle = float(pos) * exp(-log(theta) / 64 * float2(d.xy)), c = cos(angle), s = sin(angle);
    return float4(v.xy * c - v.zw * s, v.zw * c + v.xy * s);
}
struct TurnArgs { uint stride, pos; float theta; };
// Keys (rotated) and values into the cache, 8 heads. Grid: heads x tokens.
kernel void draft_kv(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                     device const ushort *gain [[buffer(2)]], device ushort *K [[buffer(3)]],
                     device ushort *V [[buffer(4)]], constant TurnArgs &a [[buffer(5)]],
                     uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint in = g.y * a.stride + g.x * 128, out = (a.pos + g.y) % ROWS * 1024 + g.x * 128;
    float4 r = turned(k + in, gain, a.pos + g.y, lane, a.theta);
    uint4 d = 2 * lane + uint4(0, 1, 64, 65);
    UNROLL for (uint i = 0; i < 4; i++) {
        K[out + d[i]] = bf_bits(r[i]);
        V[out + d[i]] = bf_bits(v[in + d[i]]);
    }
}
kernel void draft_query(device const float *x [[buffer(0)]], device const ushort *gain [[buffer(1)]],
                        device float *q [[buffer(2)]], constant TurnArgs &a [[buffer(3)]],
                        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint at = g.y * a.stride + g.x * 128;
    float4 r = turned(x + at, gain, a.pos + g.y, lane, a.theta);
    uint4 d = 2 * lane + uint4(0, 1, 64, 65);
    UNROLL for (uint i = 0; i < 4; i++) q[at + d[i]] = r[i];
}

// One head of one slot over the last tokens and the whole block. Grid: heads x 8 slots, one SIMD group each.
// sliding: the window of a slot counts from the slot itself. shared: query heads per key head.
struct LookArgs { uint stride, pos, window, sliding, shared; };
kernel void draft_attention(device const float *q [[buffer(0)]], device const ushort4 *K [[buffer(1)]],
                            device const ushort4 *V [[buffer(2)]], device float4 *out [[buffer(3)]],
                            constant LookArgs &a [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float score[WINDOW + SLOTS + 24];
    uint at = (g.y * a.stride + g.x * 128) / 4, head = g.x / a.shared * 32;
    uint end = a.pos + (a.sliding ? g.y + 1 : 0), first = min(a.pos, end > a.window ? end - a.window : 0), n = a.pos + SLOTS - first;
    float4 query[32];
    UNROLL for (uint i = 0; i < 32; i++) query[i] = ((device const float4 *)q)[at + i];
    float top = -INFINITY;
    for (uint j = lane; j < n; j += 32) {
        device const ushort4 *k = K + (first + j) % ROWS * 256 + head;
        float s = 0;
        UNROLL for (uint i = 0; i < 32; i++) s += dot(query[i], widen(k[i]));
        score[j] = s /= 11.313708499f;  // sqrt(128)
        top = max(top, s);
    }
    top = simd_max(top);
    float4 sum[32];
    UNROLL for (uint i = 0; i < 32; i++) sum[i] = 0;
    float total = 0;
    for (uint j = lane; j < n; j += 32) {
        device const ushort4 *v = V + (first + j) % ROWS * 256 + head;
        float e = exp(score[j] - top);
        total += e;
        UNROLL for (uint i = 0; i < 32; i++) sum[i] += e * widen(v[i]);
    }
    total = simd_sum(total);
    UNROLL for (uint i = 0; i < 32; i++) {
        float4 r = simd_sum(sum[i]) / total;
        if (lane == i) out[at + i] = r;
    }
}

// Two-tap conv inside the block, optionally added to the stream. delta: 2 taps x 144 groups of 16 channels.
struct ConvArgs { uint stride, add; };
kernel void draft_conv(device const float *x [[buffer(0)]], device const ushort *base [[buffer(1)]],
                       device const float *delta [[buffer(2)]], device float *out [[buffer(3)]],
                       constant ConvArgs &a [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    uint c = at.x, row = at.y * a.stride;
    float r = (widen(base[c]) + delta[row + c / 16]) * x[row + c];
    if (at.y > 0) r += (widen(base[H + c]) + delta[row + 144 + c / 16]) * x[row - a.stride + c];
    out[row + c] = a.add ? out[row + c] + r : r;
}
kernel void draft_silu(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                       device float *out [[buffer(2)]], constant uint &stride [[buffer(3)]],
                       uint2 at [[thread_position_in_grid]]) {
    uint i = at.y * stride + at.x;
    out[i] = g[i] * sigmoid(g[i]) * u[i];
}

// Shortlist, after a rank-512 stand-in for the head has scored every row (build_drafter.py). Keep the best of every
// 1024th row for each guess, then give those their exact logit. Two good rows in one bucket lose the lower one,
// which only makes a guess worse. Grid: buckets x guesses.
struct ShortArgs { uint stride, rows; };
kernel void draft_bucket(device const float *rough [[buffer(0)]], device float2 *best [[buffer(1)]],
                         constant ShortArgs &a [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    float top = -INFINITY;
    uint id = 0;
    for (uint row = at.x; row < a.rows; row += BUCKETS) {
        float s = rough[at.y * a.stride + row];
        if (s > top) top = s, id = row;
    }
    best[at.y * BUCKETS + at.x] = float2(top, as_type<float>(id));
}
kernel void draft_exact(device float2 *best [[buffer(0)]], device const ushort4 *head [[buffer(1)]],
                        device const float4 *y [[buffer(2)]], constant uint &stride [[buffer(3)]],
                        uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device float2 &b = best[g.y * BUCKETS + g.x];
    device const ushort4 *w = head + ulong(as_type<uint>(b.y)) * (H / 4);
    float s = 0;
    for (uint i = lane; i < H / 4; i += 32) s += dot(widen(w[i]), y[g.y * (stride / 4) + i]);
    s = simd_sum(s);
    if (lane == 0) b.x = s;
}

// The 7 guesses in turn: 16 candidates per slot, exact logits, then the selector's correction for the token before.
// 16 SIMD groups, one per candidate. out: 7 ids, then the drafter's probability of each.
struct PickArgs { uint stride; float softcap; };
kernel void draft_pick(device const float2 *best [[buffer(0)]], device const ushort4 *head [[buffer(1)]],
                       device const float4 *y [[buffer(2)]], device const float4 *code [[buffer(3)]],
                       device const ushort4 *before [[buffer(4)]], device const ushort4 *after [[buffer(5)]],
                       device const uint *anchor [[buffer(6)]], device uint *out [[buffer(7)]],
                       device uint *outIds [[buffer(8)]], device float *outScores [[buffer(9)]],
                       constant PickArgs &a [[buffer(10)]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint ids[SLOTS - 1][16];
    threadgroup float score[16];
    threadgroup uint previous;
    if (sg < SLOTS - 1) {
        float2 mine[32];
        UNROLL for (uint i = 0; i < 32; i++) mine[i] = best[sg * BUCKETS + i * 32 + lane];
        for (uint r = 0; r < 16; r++) {
            uint k = 0;
            for (uint i = 1; i < 32; i++) if (mine[i].x > mine[k].x) k = i;
            float top = simd_max(mine[k].x);
            uint who = simd_min(mine[k].x == top ? lane : 32u), id = as_type<uint>(mine[k].y);
            if (lane == who) mine[k].x = -INFINITY;
            id = simd_max(lane == who ? id : 0u);
            if (lane == 0) ids[sg][r] = id;
        }
        if (lane == 0) for (uint r = 0; r < 16; r++) outIds[sg * 16 + r] = ids[sg][r];
    }
    if (sg == 0 && lane == 0) previous = anchor[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint slot = 0; slot < SLOTS - 1; slot++) {
        uint id = ids[slot][sg], last = previous;
        float s = 0;
        for (uint i = lane; i < H / 4; i += 32) s += dot(widen(head[ulong(id) * (H / 4) + i]), y[slot * (a.stride / 4) + i]);
        UNROLL for (uint i = lane; i < 64; i += 32)
            s += dot(widen(after[ulong(id) * 64 + i]), widen(before[ulong(last) * 64 + i]) * code[slot * (a.stride / 4) + i]);
        s = simd_sum(s);
        if (a.softcap > 0) s = a.softcap * tanh(s / a.softcap);
        if (lane == 0) { score[sg] = s; outScores[slot * 16 + sg] = s; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0) {
            uint k = 0;
            for (uint i = 1; i < 16; i++) if (score[i] > score[k]) k = i;
            float total = 0;
            for (uint i = 0; i < 16; i++) total += exp(score[i] - score[k]);
            previous = out[slot] = ids[slot][k];
            out[SLOTS - 1 + slot] = as_type<uint>(1 / total);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Probe-only: shared Gumbel noise, identical source to sample_head.metal.
inline float gumbel_noise(uint row, uint pos, uint seed) {
    uint x = row * 0x9e3779b9u ^ pos * 0x85ebca6bu ^ seed;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    float u = clamp((float(x >> 8) + 0.5f) * (1.0f / 16777216.0f), 1.0e-7f, 0.9999999f);
    return -log(-log(u));
}
struct NoisyArgs { uint stride; float softcap; uint pos; uint seed; float invT; uint noisy; };
// Probe-only: same candidate extraction and per-lane selector reduction as draft_pick, then pick
// argmax(selector_score * invT + gumbel_noise(candidate_id, pos+slot, seed)) and chain the picked id.
kernel void draft_pick_noisy(device const float2 *best [[buffer(0)]], device const ushort4 *head [[buffer(1)]],
                             device const float4 *y [[buffer(2)]], device const float4 *code [[buffer(3)]],
                             device const ushort4 *before [[buffer(4)]], device const ushort4 *after [[buffer(5)]],
                             device const uint *anchor [[buffer(6)]], device uint *outIds [[buffer(7)]],
                             device float *outScores [[buffer(8)]], device float *outG [[buffer(9)]],
                             constant NoisyArgs &a [[buffer(10)]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint ids[SLOTS - 1][16];
    threadgroup float score[16];
    threadgroup uint previous;
    if (sg < SLOTS - 1) {
        float2 mine[32];
        UNROLL for (uint i = 0; i < 32; i++) mine[i] = best[sg * BUCKETS + i * 32 + lane];
        for (uint r = 0; r < 16; r++) {
            uint k = 0;
            for (uint i = 1; i < 32; i++) if (mine[i].x > mine[k].x) k = i;
            float top = simd_max(mine[k].x);
            uint who = simd_min(mine[k].x == top ? lane : 32u), id = as_type<uint>(mine[k].y);
            if (lane == who) mine[k].x = -INFINITY;
            id = simd_max(lane == who ? id : 0u);
            if (lane == 0) ids[sg][r] = id;
        }
    }
    if (sg == 0 && lane == 0) previous = anchor[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint slot = 0; slot < SLOTS - 1; slot++) {
        uint id = ids[slot][sg], last = previous;
        float s = 0;
        for (uint i = lane; i < H / 4; i += 32) s += dot(widen(head[ulong(id) * (H / 4) + i]), y[slot * (a.stride / 4) + i]);
        UNROLL for (uint i = lane; i < 64; i += 32)
            s += dot(widen(after[ulong(id) * 64 + i]), widen(before[ulong(last) * 64 + i]) * code[slot * (a.stride / 4) + i]);
        s = simd_sum(s);
        if (a.softcap > 0) s = a.softcap * tanh(s / a.softcap);
        if (lane == 0) { score[sg] = s; outScores[slot * 16 + sg] = s; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0) {
            uint k = 0;
            float bestV = -INFINITY;
            for (uint i = 0; i < 16; i++) {
                float g = gumbel_noise(ids[slot][i], a.pos + slot, a.seed);
                outG[slot * 16 + i] = g;
                float v = score[i] * a.invT + (a.noisy ? g : 0.0f);
                if (v > bestV || (v == bestV && ids[slot][i] < ids[slot][k])) { bestV = v; k = i; }
            }
            previous = outIds[slot] = ids[slot][k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
