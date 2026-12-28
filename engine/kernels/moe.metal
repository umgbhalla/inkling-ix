// Router, activation quantisation and the 8 chosen experts.
#include "common.h"

// (L23-L25) zeta -> 8 expert ids (best first, ties to the lower id) and their weights.
inline void route_row(device const float *zeta, device const float *bias,
                      device uint *ids, device float *gamma, uint lane, threadgroup uint *picks = nullptr) {
    // One SIMD group. Bias only affects selection, never the mixture weights.
    float p[4], score[4];
    for (uint j = 0; j < 4; j++) {
        uint e = j * 32 + lane;
        p[j] = sigmoid(zeta[e]);
        score[j] = p[j] + bias[e];
    }
    float g = 0, total = 0;
    for (uint k = 0; k < 8; k++) {
        float top = -INFINITY;
        uint arg = 0;
        for (uint j = 0; j < 4; j++)
            if (score[j] > top) { top = score[j]; arg = j; }
        float best = simd_max(top);
        uint winner = simd_min(top == best ? arg * 32 + lane : 128u);
        float value = simd_shuffle(p[arg], ushort(winner % 32));
        if (lane == winner % 32) score[arg] = -INFINITY;
        if (lane == k) {
            if (picks) picks[k] = winner;
            ids[k] = winner;
            g = value;
        }
        total += value;  // keep the original best-first sum order
    }
    if (lane < 8) gamma[lane] = 8.0f * g / total;
}
kernel void route(device const float *zeta [[buffer(0)]], device const float *bias [[buffer(1)]],
                  device uint *ids [[buffer(2)]], device float *gamma [[buffer(3)]],
                  uint lane [[thread_index_in_simdgroup]]) {
    route_row(zeta, bias, ids, gamma, lane);
}

kernel void route_chunk(device const float *zeta [[buffer(0)]], device const float *bias [[buffer(1)]],
                        device uint *ids [[buffer(2)]], device float *gamma [[buffer(3)]],
                        constant uint &stride [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint off = g.y * stride;
    route_row(zeta + off, bias, ids + off, gamma + off, lane);
}

inline float e4m3(float x) {  // nearest-even, saturating at 448
    int ex;
    float a = abs(x);
    frexp(a, ex);
    float step = ldexp(1.0f, max(ex - 1, -6) - 3);
    return copysign(min(rint(a / step) * step, 448.0f), x);
}
// Round v to the nearest scaled E2M1 value. Even codes win midpoint ties.
// Proved in lean/spec/IxSpec/QuantE2M1.lean (pick). Change both together.
// E4M3 scales times these dyadic midpoints are exactly representable in f32.
inline float scaled_e2m1(float v, float s) {
    float a = abs(v);
    float low = a < 0.75f * s ? (a > 0.25f * s ? 0.5f : 0.0f)
                              : (a > 1.25f * s ? 1.5f : 1.0f);
    float high = a < 3.5f * s ? (a > 2.5f * s ? 3.0f : 2.0f)
                             : (a > 5.0f * s ? 6.0f : 4.0f);
    return s > 0 ? copysign((a < 1.75f * s ? low : high) * s, v) : 0.0f;
}

// (Q2) NVFP4 fake quantisation. One threadgroup per row, one thread per block of 16.
inline void quant_nvfp4_row(device const float *x, device float *y,
                            uint row, uint b, uint blocks, uint lane, uint group, uint groups,
                            threadgroup float *peaks) {
    // The 72- and 144-block rows end in 8 and 16 lanes. Both cover all group peaks.
    device const float *in = x + (row * blocks + b) * 16;
    float peak = 0;
    for (uint i = 0; i < 16; i++) peak = max(peak, abs(in[i]));
    float groupPeak = simd_max(peak);
    if (lane == 0) peaks[group] = groupPeak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = simd_max(lane < groups ? peaks[lane] : 0.0f);
    float enc = amax > 0 ? 1536.0f / amax : 0.0f;
    float s6 = e4m3(min(peak * enc / 6.0f, 448.0f)), s4 = e4m3(min(peak * enc / 4.0f, 448.0f));
    float q6[16], q4[16], err6 = 0, err4 = 0;
    for (uint i = 0; i < 16; i++) {
        float v = in[i] * enc;
        q6[i] = scaled_e2m1(v, s6);
        q4[i] = scaled_e2m1(v, s4);
        err6 += abs(q6[i] - v);
        err4 += abs(q4[i] - v);
    }
    for (uint i = 0; i < 16; i++) y[(row * blocks + b) * 16 + i] = (err4 < err6 ? q4[i] : q6[i]) * (amax / 1536.0f);
}
kernel void quant_nvfp4(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        uint row [[threadgroup_position_in_grid]], uint b [[thread_position_in_threadgroup]],
                        uint blocks [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint group [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float peaks[5];
    quant_nvfp4_row(x, y, row, b, blocks, lane, group, groups, peaks);
}

kernel void quant_nvfp4_chunk(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                              constant uint &stride [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                              uint2 b [[thread_position_in_threadgroup]], uint2 blocks [[threads_per_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]],
                              uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float peaks[5];
    uint off = g.y * stride;
    quant_nvfp4_row(x + off, y + off, g.x, b.x, blocks.x, lane, group, groups, peaks);
}

// (X2) Both MXFP8 paths derive the same power-of-two scale from a block maximum.
inline int mx_exponent(float peak) {
    int ex;
    float m = frexp(peak / 448.0f, ex);
    return clamp(m > 0.5f ? ex : ex - 1, -127, 127);
}

// (X2) One SIMD group covers one block. Only the maximum crosses lanes.
kernel void mx_simd(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    constant uint &stride [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                    uint2 size [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint i = group.y * stride + group.x * size.x + sg * 32 + lane;
    float v = x[i];
    int k = mx_exponent(simd_max(abs(v)));
    y[i] = ldexp(e4m3(ldexp(v, -k)), k);
}

inline void quant_mxfp8_row(device const float *x, device float *y, uint b) {
    float peak = 0;
    for (uint i = 0; i < 32; i++) peak = max(peak, abs(x[b * 32 + i]));
    int k = mx_exponent(peak);
    for (uint i = 0; i < 32; i++) y[b * 32 + i] = ldexp(e4m3(ldexp(x[b * 32 + i], -k)), k);
}
kernel void quant_mxfp8(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        uint b [[thread_position_in_grid]]) {
    quant_mxfp8_row(x, y, b);
}

kernel void quant_mxfp8_chunk(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                              constant uint &stride [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {
    uint off = i.y * stride;
    quant_mxfp8_row(x + off, y + off, i.x);
}

// Two signed E2M1 nibbles occupy the low bits of adjacent 16-bit words.
// Shifting the exponent and mantissa into a half gives exactly 2^-14
// times their value. Restore the power of two after widening.
inline float2 e2m1_pair(uint pair, bool lifted = false) {
    uint bits = ((pair & 0x00070007u) << 9) | ((pair & 0x00080008u) << 12);
    float2 raw = float2(as_type<half2>(bits));
    return lifted ? raw : raw * 0x1p14f;
}

// (Q1, Q3, Q6) NVFP4 expert rows, 4 rows per threadgroup, 8 chains per row, 8 weights per step.
struct ExpertArgs { uint cols, perSlot; };  // perSlot: each slot has its own input row
kernel void expert_nvfp4(device const uint *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                         device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                         device const uint *ids [[buffer(4)]], device const float4 *x [[buffer(5)]],
                         device float *y [[buffer(6)]], constant ExpertArgs &a [[buffer(7)]],
                         device const float *fp8 [[buffer(8)]],
                         uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    uint out = group * 4 + tid / 8, lane = tid % 8;
    uint slot = out / H, e = ids[slot], words = a.cols / 8;
    ulong row = ulong(e) * H + out % H;
    float outer = amax[e] / denom[0], sum = 0;
    device const uint *w = codes + row * words;
    device const uchar *s = scales + row * (words / 2);
    device const float4 *in = x + (a.perSlot ? slot * (a.cols / 4) : 0);
    #pragma clang loop unroll_count(6)
    for (uint i = lane; i < words; i += 8) {
        uint c = w[i];
        float scale = fp8[s[i / 2]] * outer;
        // At each shift, decode columns j and j+4 together.
        float2 v0 = e2m1_pair(c), v1 = e2m1_pair(c >> 4);
        float2 v2 = e2m1_pair(c >> 8), v3 = e2m1_pair(c >> 12);
        sum = chain(sum, in[i * 2], float4(v0.x, v1.x, v2.x, v3.x) * scale);
        sum = chain(sum, in[i * 2 + 1], float4(v0.y, v1.y, v2.y, v3.y) * scale);
    }
    threadgroup float part[32];
    part[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        sum = 0;
        for (uint i = 0; i < 8; i++) sum += part[tid + i];
        y[out] = bf(sum);
    }
}

// (X1, X3, X6) MXFP8 expert rows, the same shape with 16 weights per step. One scale per 32 columns.
kernel void expert_mxfp8(device const uchar4 *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                         device const uint *ids [[buffer(4)]], device const float4 *x [[buffer(5)]],
                         device float *y [[buffer(6)]], constant ExpertArgs &a [[buffer(7)]],
                         device const float *fp8 [[buffer(8)]],
                         uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    uint out = group * 4 + tid / 8, lane = tid % 8;
    uint slot = out / H, blocks = a.cols / 16;
    ulong row = ulong(ids[slot]) * H + out % H;
    device const uchar4 *w = codes + row * blocks * 4;
    device const uchar *s = scales + row * (blocks / 2);
    device const float4 *in = x + (a.perSlot ? slot * (a.cols / 4) : 0);
    float sum = 0;
    for (uint b = lane; b < blocks; b += 8) {
        float scale = as_type<float>(uint(s[b / 2]) << 23);
        UNROLL for (uint i = b * 4; i < b * 4 + 4; i++) {
            uchar4 c = w[i];
            sum = chain(sum, in[i], float4(fp8[c.x], fp8[c.y], fp8[c.z], fp8[c.w]) * scale);
        }
    }
    threadgroup float part[32];
    part[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        sum = 0;
        for (uint i = 0; i < 8; i++) sum += part[tid + i];
        y[out] = bf(sum);
    }
}

// (Q4) Rows of h alternate gate and up.
inline void swiglu_row(device const float *h, device const float *gamma,
                       device float *act, uint i) {
    float g = h[2 * i], u = h[2 * i + 1];
    act[i] = bf(4 * tanh(g / 4) * sigmoid(g) * 25 * tanh(u / 25) * gamma[i / 1152]);
}
kernel void swiglu(device const float *h [[buffer(0)]], device const float *gamma [[buffer(1)]],
                   device float *act [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    swiglu_row(h, gamma, act, i);
}

kernel void swiglu_chunk(device const float *h [[buffer(0)]], device const float *gamma [[buffer(1)]],
                         device float *act [[buffer(2)]], constant uint &stride [[buffer(3)]],
                         uint2 i [[thread_position_in_grid]]) {
    uint off = i.y * stride;
    swiglu_row(h + off, gamma + off, act + off, i.x);
}

// ---- Prompt chunks: tokens that chose the same expert share one read of its weights ----

// Up to 16 users of one expert. An item is token * 8 + slot. Empty places repeat the last item.
struct Tile { uint expert, count, item[16]; };
// Classes 1, 2 and 3 hold at most one tile per expert, so SPAN places each. Full tiles (class 0) come after them:
// at most (4096 + 128 * 7) / 16 = 312 for a chunk of 512 tokens. Engine.swift computes the same bound.
constant uint SPAN = 128;

// The short check has at most eight tokens, each with eight distinct picks.
// One thread owns each expert. A set bit names the token * 8 + slot.
inline uint matches(uint4 a, uint4 b, uint e) {
    uint4 flags = select(uint4(0), uint4(1,2,4,8), a == e)
                | select(uint4(0), uint4(16,32,64,128), b == e);
    return flags.x | flags.y | flags.z | flags.w;
}

inline uint take_item(thread uint2 &mask) {
    bool low = mask.x != 0;
    uint bits = low ? mask.x : mask.y;
    uint item = (low ? 0u : 32u) + ctz(bits);
    if (low) mask.x &= bits - 1;
    else mask.y &= bits - 1;
    return item;
}

inline void short_tile(device Tile &tile, uint e, uint count, thread uint2 &mask) {
    uint a = take_item(mask);
    uint b = count > 1 ? take_item(mask) : a;
    uint c = count > 2 ? take_item(mask) : b;
    uint d = count > 3 ? take_item(mask) : c;
    tile.expert = e;
    tile.count = count;
    device uint2 *item = reinterpret_cast<device uint2 *>(tile.item);
    item[0] = uint2(a,b);
    item[1] = uint2(c,d);
    UNROLL for (uint i=2; i<8; i++) item[i] = uint2(d);
}

// The tiles of a step of at most 8 tokens, from the picks its router left in threadgroup memory. One thread per expert.
inline void short_plan(threadgroup uint *picks, threadgroup uint *totals,
                       device Tile *tiles, device uint *grid, uint e, uint sg, uint lane) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 mask = 0;
    uint before = 0, users = 0;
    if (e < 128) {
        threadgroup const uint4 *v = reinterpret_cast<threadgroup const uint4 *>(picks);
        UNROLL for (uint t = 0; t < 4; t++) {
            mask.x |= matches(v[2 * t], v[2 * t + 1], e) << (8 * t);
            mask.y |= matches(v[8 + 2 * t], v[9 + 2 * t], e) << (8 * t);
        }
        users = popcount(mask.x) + popcount(mask.y);
        // Pack the quad and pair counts in one prefix. Neither can exceed 64.
        uint quads = uint(users >= 3) + uint(users >= 7);
        uint pairs = uint(users == 1 || users == 2 || users == 5 || users == 6);
        uint mine = quads + (pairs << 16);
        before = simd_prefix_exclusive_sum(mine);
        if (lane == 31) totals[sg] = before + mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        uint n = totals[0] + totals[1] + totals[2] + totals[3];
        UNROLL for (uint k = 0; k < 4; k++) {
            grid[3 * k] = H / (k < 2 ? 16 : THIN_ROWS);
            grid[3 * k + 1] = k < 2 ? 0 : k == 2 ? n & 65535u : n >> 16;
            grid[3 * k + 2] = 1;
        }
    }
    if (users == 0) return;
    UNROLL for (uint g = 0; g < 3; g++) if (g < sg) before += totals[g];
    uint quad = SPAN + (before & 65535u), pair = 2 * SPAN + (before >> 16);
    short_tile(tiles[users > 2 ? quad : pair], e, min(4u, users), mask);
    if (users > 4) short_tile(tiles[users > 6 ? quad + 1 : pair], e, users - 4, mask);
}

// Router and tile plan of a short step in one group. The first simdgroups route one token each.
kernel void route_short(device const float *zeta [[buffer(0)]], device const float *bias [[buffer(1)]],
                        device uint *ids [[buffer(2)]], device float *gamma [[buffer(3)]],
                        device Tile *tiles [[buffer(4)]], device uint *grid [[buffer(5)]],
                        constant uint2 &a [[buffer(6)]], uint tid [[thread_position_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 storage[16];
    threadgroup uint totals[4];
    threadgroup uint *picks = reinterpret_cast<threadgroup uint *>(storage);
    if (tid >= a.x * 8 && tid < 64) picks[tid] = 128;
    if (sg < a.x) {
        uint off = sg * a.y;
        route_row(zeta + off, bias, ids + off, gamma + off, lane, picks + sg * 8);
    }
    short_plan(picks, totals, tiles, grid, tid, sg, lane);
}

// Group all (token, slot) pairs of the chunk by expert and cut them into tiles. One thread per expert.
// Full tiles have 16 users (class 0). What is left over goes to the narrowest class that holds it: 16, 8, 4 or 2 users.
// Steps of at most 8 tokens never use the class of 8: 5 to 8 users become 4 and the rest.
kernel void plan_experts(device const uint *ids [[buffer(0)]], device Tile *tiles [[buffer(1)]],
                         device uint *grid [[buffer(2)]], constant uint2 &a [[buffer(3)]],  // tokens, stride
                         uint group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint e = group * 32 + lane;
    // Presence bit per (token, expert): 512 tokens pack into 16 words per expert (8 KiB).
    threadgroup atomic_uint bits[16][128];
    uint blocks = (a.x + 31) / 32;
    for (uint b = 0; b < blocks; b++) atomic_store_explicit(&bits[b][e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = e; i < a.x * 8; i += 128) {
        uint token = i / 8, slot = i % 8, expert = ids[token * a.y + slot];
        if (expert < 128)
            atomic_fetch_or_explicit(&bits[token / 32][expert], 1u << (token % 32), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint users = 0;
    for (uint b = 0; b < blocks; b++)
        users += popcount(atomic_load_explicit(&bits[b][e], memory_order_relaxed));
    uint left = users % 16, last = left > 8 ? 0 : left > 4 ? 1 : left > 2 ? 2 : 3;
    uint4 mine = uint4(users / 16, 0, 0, 0);
    // In a check of at most 8 tokens a tile for 8 users is slower than two narrow ones.
    bool split = a.x <= 8 && left > 4;
    if (split) { mine[2]++; mine[left > 6 ? 2 : 3]++; }
    else if (left) mine[last]++;

    // Prefix within each SIMD group, then add the preceding groups.
    threadgroup uint4 need[4];
    uint4 before = simd_prefix_exclusive_sum(mine);
    if (lane == 31) need[group] = before + mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 first = uint4(3, 0, 1, 2) * SPAN + before, total = 0;
    UNROLL for (uint g = 0; g < 4; g++) {
        if (g < group) first += need[g];
        total += need[g];
    }

    // Consume the lowest token first to preserve token order.
    uint k = 0;
    for (uint b = 0; b < blocks; b++) {
        uint choices = atomic_load_explicit(&bits[b][e], memory_order_relaxed);
        while (choices) {
            uint token = b * 32 + ctz(choices);
            choices &= choices - 1;
            uint slot = 0;
            for (uint s = 0; s < 8; s++) if (ids[token * a.y + s] == e) { slot = s; break; }
            uint width = split ? 4 : 16, place = k % width;
            device Tile &t = tiles[split ? (k < 4 ? first[2] : left > 6 ? first[2] + 1 : first[3])
                                         : k / 16 < mine[0] ? first[0] + k / 16 : first[last]];
            if (place == 0) {
                t.expert = e;
                t.count = min(width, users - k);
            }
            uint end = k + 1 == users || place + 1 == width ? 16 : place + 1;  // the last user fills the empty places
            for (uint j = place; j < end; j++) t.item[j] = token * 8 + slot;
            k++;
        }
    }
    if (e == 0) {
        UNROLL for (uint c = 0; c < 4; c++) {
            grid[c * 3] = H / (c < 2 ? 16 : THIN_ROWS);  // rows per threadgroup
            grid[c * 3 + 1] = total[c];
            grid[c * 3 + 2] = 1;
        }
    }
}

struct TileArgs { uint cols, perSlot, stride; };

// THIN_ROWS rows, eight chains per row, two rows per thread. A thread loads each input once for both of its rows
// and decodes each weight once for all actual users.
template <uint USERS, bool NVFP4>
inline void thin_rows(device const uint *codes, device const uchar *scales,
                      device const float *amax, device const float *denom,
                      device const Tile &tile, device const float *x, device float *y,
                      constant TileArgs &a, device const float *fp8, uint group,
                      uint tid, threadgroup float (*part)[THIN_ROWS * 8]) {
    const uint R = THIN_ROWS / 4;
    uint lane = tid % 8, mine = tid / 8 * R, words = a.cols / (NVFP4 ? 8 : 4);  // one word is 4 bytes
    float outer = NVFP4 ? amax[tile.expert] / denom[0] : 1;
    device const uint *w[R];
    device const uchar *s[R];
    UNROLL for (uint r = 0; r < R; r++) {
        ulong row = ulong(tile.expert) * H + group * THIN_ROWS + mine + r;
        w[r] = codes + row * words;
        s[r] = scales + row * (words / (NVFP4 ? 2 : 8));
    }
    device const float4 *in[USERS];
    float sum[R][USERS];
    UNROLL for (uint t = 0; t < USERS; t++) {
        uint item = tile.item[t];
        in[t] = (device const float4 *)(x + item / 8 * a.stride + (a.perSlot ? item % 8 * a.cols : 0));
        UNROLL for (uint r = 0; r < R; r++) sum[r][t] = 0;
    }
    // Unrolling the long loops helps one or two users and hurts three or four.
    if (NVFP4) {
        _Pragma("clang loop unroll_count(USERS <= 2 ? 4 : 1)")
        for (uint i = lane; i < words; i += 8) {
            float4 lo[USERS], hi[USERS];
            UNROLL for (uint t = 0; t < USERS; t++) { lo[t] = in[t][i * 2]; hi[t] = in[t][i * 2 + 1]; }
            UNROLL for (uint r = 0; r < R; r++) {
                uint c = w[r][i];
                float scale = fp8[s[r][i / 2]] * outer;
                // For these scales 2^14 changes only the exponent, so lifting the scale gives the same product.
                constexpr bool lift = USERS <= 2;
                if (lift) scale *= 0x1p14f;
                float2 v0 = e2m1_pair(c, lift), v1 = e2m1_pair(c >> 4, lift);
                float2 v2 = e2m1_pair(c >> 8, lift), v3 = e2m1_pair(c >> 12, lift);
                float4 first = float4(v0.x, v1.x, v2.x, v3.x) * scale, second = float4(v0.y, v1.y, v2.y, v3.y) * scale;
                UNROLL for (uint t = 0; t < USERS; t++) sum[r][t] = chain(chain(sum[r][t], lo[t], first), hi[t], second);
            }
        }
    } else {
        _Pragma("clang loop unroll_count(USERS <= 2 ? 4 : 1)")
        for (uint b = lane * 4; b < words; b += 32) {
            float scale[R];
            UNROLL for (uint r = 0; r < R; r++) scale[r] = as_type<float>(uint(s[r][b / 8]) << 23);
            UNROLL for (uint i = b; i < b + 4; i++) {
                float4 v[USERS];
                UNROLL for (uint t = 0; t < USERS; t++) v[t] = in[t][i];
                UNROLL for (uint r = 0; r < R; r++) {
                    uchar4 c = as_type<uchar4>(w[r][i]);
                    float4 m = float4(fp8[c.x], fp8[c.y], fp8[c.z], fp8[c.w]) * scale[r];
                    UNROLL for (uint t = 0; t < USERS; t++) sum[r][t] = chain(sum[r][t], v[t], m);
                }
            }
        }
    }
    UNROLL for (uint r = 0; r < R; r++) UNROLL for (uint t = 0; t < USERS; t++) part[t][(mine + r) * 8 + lane] = sum[r][t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < THIN_ROWS * USERS; i += 32) {
        uint row = i / USERS, t = i % USERS, item = tile.item[t];
        if (t >= tile.count) continue;
        float total = 0;
        for (uint c = 0; c < 8; c++) total += part[t][row * 8 + c];
        y[item / 8 * a.stride + item % 8 * H + group * THIN_ROWS + row] = bf(total);
    }
}

template <uint USERS, bool NVFP4>
kernel void expert_thin(device const uint *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                        device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                        device const Tile *tiles [[buffer(4)]], device const float *x [[buffer(5)]],
                        device float *y [[buffer(6)]], constant TileArgs &a [[buffer(7)]],
                        device const float *fp8 [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_simdgroup]]) {
    device const Tile &tile = tiles[group.y];
    threadgroup float part[USERS][THIN_ROWS * 8];
    // The planner sends one or two users to a pair, three or four to a quad.
    // Select once per group so the inner loop has no checks for padding.
    if (tile.count == USERS) {
        thin_rows<USERS, NVFP4>(codes, scales, amax, denom, tile, x, y, a, fp8, group.x, tid, part);
    } else {
        thin_rows<USERS - 1, NVFP4>(codes, scales, amax, denom, tile, x, y, a, fp8, group.x, tid, part);
    }
}

// 16 rows of one expert by USERS items. A lane decodes elements (r, k) and (r, k + 1) of each 8x8 weight matrix.
// Which elements a lane holds is measured, not documented: probes/chunk-mm/order.swift checks it.
template <uint USERS, bool NVFP4>
kernel void expert_tile(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                        device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                        device const Tile *tiles [[buffer(4)]], device const float *x [[buffer(5)]],
                        device float *y [[buffer(6)]], constant TileArgs &a [[buffer(7)]],
                        device const float *fp8 [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    device const Tile &tile = tiles[group.y];
    const uint BLOCK = NVFP4 ? 8 : 16;
    uint r = lane % 8 / 2 + lane / 16 * 4, k = lane % 2 * 2 + lane / 8 % 2 * 4;
    uint first = group.x * 16 + r, rowBytes = NVFP4 ? a.cols / 2 : a.cols, rowScales = a.cols / (NVFP4 ? 16 : 32);
    ulong row = ulong(tile.expert) * H + first;
    float outer = NVFP4 ? amax[tile.expert] / denom[0] : 1;
    device const uchar *w = codes + row * rowBytes + (NVFP4 ? k / 2 : k), *s = scales + row * rowScales;
    // The input matrix has columns as rows: this lane holds column c + r of users k and k + 1.
    device const float *in[USERS / 8][2];
    simdgroup_float8x8 total[2][USERS / 8];
    UNROLL for (uint j = 0; j < USERS / 8; j++) {
        UNROLL for (uint i = 0; i < 2; i++) {
            uint item = tile.item[j * 8 + k + i];
            in[j][i] = x + item / 8 * a.stride + (a.perSlot ? item % 8 * a.cols : 0) + r;
            total[i][j] = simdgroup_float8x8(0);
        }
    }
    for (uint p = 0; p < 8; p++) {
        simdgroup_float8x8 part[2][USERS / 8];
        UNROLL for (uint i = 0; i < 2; i++) UNROLL for (uint j = 0; j < USERS / 8; j++) part[i][j] = simdgroup_float8x8(0);
        for (uint b = p * BLOCK; b < a.cols; b += 8 * BLOCK) UNROLL for (uint c = b; c < b + BLOCK; c += 8) {
            simdgroup_float8x8 u[USERS / 8], v;
            UNROLL for (uint j = 0; j < USERS / 8; j++) mine(u[j]) = float2(in[j][0][c], in[j][1][c]);
            UNROLL for (uint i = 0; i < 2; i++) {
                if (NVFP4) {
                    uint code = w[i * 8 * rowBytes + c / 2];
                    mine(v) = e2m1_pair(code | code << 12) * (fp8[s[i * 8 * rowScales + c / 16]] * outer);
                } else {
                    device const uchar *code = w + i * 8 * rowBytes + c;
                    mine(v) = float2(fp8[code[0]], fp8[code[1]]) * as_type<float>(uint(s[i * 8 * rowScales + c / 32]) << 23);
                }
                UNROLL for (uint j = 0; j < USERS / 8; j++) simdgroup_multiply_accumulate(part[i][j], v, u[j], part[i][j]);
            }
        }
        UNROLL for (uint i = 0; i < 2; i++) UNROLL for (uint j = 0; j < USERS / 8; j++) mine(total[i][j]) += mine(part[i][j]);
    }
    UNROLL for (uint i = 0; i < 2; i++) UNROLL for (uint j = 0; j < USERS / 8; j++) UNROLL for (uint n = 0; n < 2; n++) {
        uint user = j * 8 + k + n, item = tile.item[user];
        if (user < tile.count) y[item / 8 * a.stride + item % 8 * H + first + i * 8] = bf(mine(total[i][j])[n]);
    }
}
#define EXPERT_TILE(NAME, KIND, USERS, NVFP4, CODES) template [[host_name(NAME)]] kernel void KIND<USERS, NVFP4>( \
    device const CODES *, device const uchar *, device const float *, device const float *, device const Tile *, \
    device const float *, device float *, constant TileArgs &, device const float *, uint2, uint);
EXPERT_TILE("expert_nvfp4_16", expert_tile, 16, true, uchar)
EXPERT_TILE("expert_nvfp4_8", expert_tile, 8, true, uchar)
EXPERT_TILE("expert_nvfp4_4", expert_thin, 4, true, uint)
EXPERT_TILE("expert_nvfp4_2", expert_thin, 2, true, uint)
EXPERT_TILE("expert_mxfp8_16", expert_tile, 16, false, uchar)
EXPERT_TILE("expert_mxfp8_8", expert_tile, 8, false, uchar)
EXPERT_TILE("expert_mxfp8_4", expert_thin, 4, false, uint)
EXPERT_TILE("expert_mxfp8_2", expert_thin, 2, false, uint)
