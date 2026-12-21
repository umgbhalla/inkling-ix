// Router, activation quantisation and the 8 chosen experts.
#include "common.h"

// (L23-L25) zeta -> 8 expert ids (best first, ties to the lower id) and their weights.
kernel void route(device const float *zeta [[buffer(0)]], device const float *bias [[buffer(1)]],
                  device uint *ids [[buffer(2)]], device float *gamma [[buffer(3)]],
                  uint lane [[thread_index_in_simdgroup]]) {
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
        if (lane == k) { ids[k] = winner; g = value; }
        total += value;  // keep the original best-first sum order
    }
    if (lane < 8) gamma[lane] = 8.0f * g / total;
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
kernel void quant_nvfp4(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        uint row [[threadgroup_position_in_grid]], uint b [[thread_position_in_threadgroup]],
                        uint blocks [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint group [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    // The 72- and 144-block rows end in 8 and 16 lanes. Both cover all group peaks.
    threadgroup float peaks[5];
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

// (X2) MXFP8 fake quantisation. One thread per block of 32.
kernel void quant_mxfp8(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        uint b [[thread_position_in_grid]]) {
    float peak = 0;
    for (uint i = 0; i < 32; i++) peak = max(peak, abs(x[b * 32 + i]));
    int ex;
    float m = frexp(peak / 448.0f, ex);
    int k = clamp(m > 0.5f ? ex : ex - 1, -127, 127);
    for (uint i = 0; i < 32; i++) y[b * 32 + i] = ldexp(e4m3(ldexp(x[b * 32 + i], -k)), k);
}

// Two signed E2M1 nibbles occupy the low bits of adjacent 16-bit words.
// Shifting the exponent and mantissa into a half gives exactly 2^-14
// times their value. Restore the power of two after widening.
inline float2 e2m1_pair(uint pair) {
    uint bits = ((pair & 0x00070007u) << 9) | ((pair & 0x00080008u) << 12);
    return float2(as_type<half2>(bits)) * 0x1p14f;
}

// (Q1, Q3, Q6) NVFP4 expert rows, 4 rows per threadgroup, 8 weights per lane (ix-astra's layout).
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
    float outer = amax[e] / denom[0];
    device const uint *w = codes + row * words;
    device const uchar *s = scales + row * (words / 2);
    device const float4 *in = x + (a.perSlot ? slot * (a.cols / 4) : 0);
    float4 p = 0, q = 0;
    #pragma clang loop unroll_count(6)
    for (uint i = lane; i < words; i += 8) {
        uint c = w[i];
        float scale = fp8[s[i / 2]] * outer;
        // At each shift, decode columns j and j+4 together.
        float2 v0 = e2m1_pair(c), v1 = e2m1_pair(c >> 4);
        float2 v2 = e2m1_pair(c >> 8), v3 = e2m1_pair(c >> 12);
        p += in[i * 2] * (float4(v0.x, v1.x, v2.x, v3.x) * scale);
        q += in[i * 2 + 1] * (float4(v0.y, v1.y, v2.y, v3.y) * scale);
    }
    threadgroup float4 part[64];
    part[tid * 2] = p;
    part[tid * 2 + 1] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float sum = 0;
        for (uint i = 0; i < 16; i++) { float4 t = part[tid * 2 + i]; sum += t.x; sum += t.y; sum += t.z; sum += t.w; }
        y[out] = bf(sum);
    }
}

// (X1, X3, X6) MXFP8 expert rows, 4 rows per threadgroup, 4 weights per lane.
kernel void expert_mxfp8(device const uchar4 *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                         device const uint *ids [[buffer(4)]], device const float4 *x [[buffer(5)]],
                         device float *y [[buffer(6)]], constant ExpertArgs &a [[buffer(7)]],
                         device const float *fp8 [[buffer(8)]],
                         uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    uint out = group * 4 + tid / 8, lane = tid % 8;
    uint slot = out / H, words = a.cols / 4;
    ulong row = ulong(ids[slot]) * H + out % H;
    device const uchar4 *w = codes + row * words;
    device const uchar *s = scales + row * (words / 8);
    device const float4 *in = x + (a.perSlot ? slot * words : 0);
    float4 p = 0;
    #pragma clang loop unroll_count(6)
    for (uint i = lane; i < words; i += 8) {
        uchar4 c = w[i];
        p += in[i] * (float4(fp8[c.x], fp8[c.y], fp8[c.z], fp8[c.w]) * as_type<float>(uint(s[i / 8]) << 23));
    }
    threadgroup float4 part[32];
    part[tid] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float sum = 0;
        for (uint i = 0; i < 8; i++) { float4 t = part[tid + i]; sum += t.x; sum += t.y; sum += t.z; sum += t.w; }
        y[out] = bf(sum);
    }
}

// (Q4) Rows of h alternate gate and up.
kernel void swiglu(device const float *h [[buffer(0)]], device const float *gamma [[buffer(1)]],
                   device float *act [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float g = h[2 * i], u = h[2 * i + 1];
    act[i] = bf(4 * tanh(g / 4) * sigmoid(g) * 25 * tanh(u / 25) * gamma[i / 1152]);
}

// ---- Prompt chunks: tokens that chose the same expert share one read of its weights ----

// Tile shape. ROWS * USERS is at most 32, because one lane finishes one output.
constant uint ROWS = 4, USERS = 4;

// Up to USERS users of one expert. An item is token * 8 + slot. Empty places repeat the last item.
struct Tile { uint expert, count, item[USERS]; };

// Group all (token, slot) pairs of the chunk by expert and cut them into tiles. One thread per expert.
kernel void plan_experts(device const uint *ids [[buffer(0)]], device Tile *tiles [[buffer(1)]],
                         device uint *grid [[buffer(2)]], constant uint2 &a [[buffer(3)]],  // tokens, stride
                         uint e [[thread_position_in_threadgroup]]) {
    threadgroup uint need[128];
    uint users = 0;
    for (uint i = 0; i < a.x * 8; i++) users += ids[i / 8 * a.y + i % 8] == e;
    need[e] = (users + USERS - 1) / USERS;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint first = 0, total = 0;
    for (uint i = 0; i < 128; i++) {
        if (i < e) first += need[i];
        total += need[i];
    }
    uint k = 0, last = 0;
    for (uint i = 0; i < a.x * 8; i++)
        if (ids[i / 8 * a.y + i % 8] == e) {
            tiles[first + k / USERS].item[k % USERS] = last = i;
            k++;
        }
    for (; k % USERS; k++) tiles[first + k / USERS].item[k % USERS] = last;
    for (uint t = 0; t < need[e]; t++) {
        tiles[first + t].expert = e;
        tiles[first + t].count = min(USERS, users - t * USERS);
    }
    if (e == 0) {
        grid[0] = H / ROWS;
        grid[1] = total;
        grid[2] = 1;
    }
}

struct TileArgs { uint cols, perSlot, stride; };
inline uint item_input(uint item, constant TileArgs &a) {
    return item / 8 * a.stride + (a.perSlot ? item % 8 * a.cols : 0);
}
inline uint item_output(uint item, constant TileArgs &a) { return item / 8 * a.stride + item % 8 * H; }

// ROWS rows by USERS items per SIMD group. Each lane owns two of the 64 partial sums of every output
// (columns 2 * lane and 2 * lane + 1, mod 64). Final order as in expert_nvfp4, so the bits are the same.
kernel void expert_nvfp4_tile(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                              device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                              device const Tile *tiles [[buffer(4)]], device const float *x [[buffer(5)]],
                              device float *y [[buffer(6)]], constant TileArgs &a [[buffer(7)]],
                              device const float *fp8 [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    device const Tile &tile = tiles[group.y];
    uint first = group.x * ROWS, nb = a.cols / 64;
    ulong row = ulong(tile.expert) * H + first;
    float outer = amax[tile.expert] / denom[0];
    device const uchar *w = codes + row * nb * 32 + lane, *s = scales + row * nb * 4 + lane / 8;
    device const float2 *in[USERS];
    float2 acc[ROWS][USERS];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < USERS; k++) {
        in[k] = (device const float2 *)(x + item_input(tile.item[k], a)) + lane;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < ROWS; r++) acc[r][k] = 0;
    }
    for (uint b = 0; b < nb; b++) {
        float2 u[USERS];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < USERS; k++) u[k] = in[k][b * 32];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < ROWS; r++) {
            uint c = w[(r * nb + b) * 32];
            float2 v = e2m1_pair(c | c << 12) * (fp8[s[(r * nb + b) * 4]] * outer);
            #pragma clang loop unroll(full)
            for (uint k = 0; k < USERS; k++) acc[r][k] += u[k] * v;
        }
    }
    threadgroup float2 part[ROWS * USERS][32];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ROWS * USERS; i++) part[i][lane] = acc[i / USERS][i % USERS];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < ROWS * USERS && lane % USERS < tile.count) {
        float sum = 0;
        for (uint i = 0; i < 32; i++) { sum += part[lane][i].x; sum += part[lane][i].y; }
        y[item_output(tile.item[lane % USERS], a) + first + lane / USERS] = bf(sum);
    }
}

// The same for MXFP8, which has 32 partial sums per output: one per lane.
kernel void expert_mxfp8_tile(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                              device const Tile *tiles [[buffer(4)]], device const float *x [[buffer(5)]],
                              device float *y [[buffer(6)]], constant TileArgs &a [[buffer(7)]],
                              device const float *fp8 [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    device const Tile &tile = tiles[group.y];
    uint first = group.x * ROWS, nb = a.cols / 32;
    ulong row = ulong(tile.expert) * H + first;
    device const uchar *w = codes + row * nb * 32 + lane, *s = scales + row * nb;
    device const float *in[USERS];
    float acc[ROWS][USERS];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < USERS; k++) {
        in[k] = x + item_input(tile.item[k], a) + lane;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < ROWS; r++) acc[r][k] = 0;
    }
    for (uint b = 0; b < nb; b++) {
        float u[USERS];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < USERS; k++) u[k] = in[k][b * 32];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < ROWS; r++) {
            float v = fp8[w[(r * nb + b) * 32]] * as_type<float>(uint(s[r * nb + b]) << 23);
            #pragma clang loop unroll(full)
            for (uint k = 0; k < USERS; k++) acc[r][k] += u[k] * v;
        }
    }
    threadgroup float part[ROWS * USERS][32];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ROWS * USERS; i++) part[i][lane] = acc[i / USERS][i % USERS];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < ROWS * USERS && lane % USERS < tile.count) {
        float sum = 0;
        for (uint i = 0; i < 32; i++) sum += part[lane][i];
        y[item_output(tile.item[lane % USERS], a) + first + lane / USERS] = bf(sum);
    }
}
