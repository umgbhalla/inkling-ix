// Prompt attention where N tokens share every read of a key and a value. Same bits as attention_chunk.
// Tokens of a group are 8 apart, so a key is in the same chain for all of them (IxSpec.Attention, same_chain, shared_reads).
//
// Launch: 8 * tokens / N groups of 256 threads. tokens must be a multiple of 8 * N. Buffers as for attention_chunk.
// Allowed when every window starts at key 0 (global, or pos + tokens <= 1024) or every window is full (pos >= 1023).
#include "common.h"

struct AttnChunkArgs { uint pos, stride, cap, window; };

// The tokens of one group: their last and first key, and where they keep their data.
template <uint N> struct Group { uint kv, pos[N], first[N], off[N]; bool global; };

template <uint N, bool Guard>
inline void score_key(uint j, float4 k, thread const Group<N> &g, thread const float4 (&q)[N][3], thread float (&top)[N][3],
                      device const float *bias, device float *score, uint cap, uint lane) {
    UNROLL for (uint n = 0; n < N; n++) {
        if (Guard && (j < g.first[n] || j > g.pos[n])) continue;
        uint dist = g.pos[n] - j;
        UNROLL for (uint h = 0; h < 3; h++) {
            uint head = 3 * g.kv + h;
            float s = simd_sum(dot(q[n][h], k)) / sqrt(128.0f);
            if (!g.global || dist < 1024) s = s + bias[g.off[n] + head * 1024 + dist];
            if (lane == 0) score[g.off[n] + head * cap + (j - g.first[n])] = s;
            top[n][h] = max(top[n][h], s);
        }
    }
}

template <uint N, bool Guard>
inline void add_value(uint j, float4 v, thread const Group<N> &g, thread const float (&top)[N][3], thread float (&z)[N][3],
                      thread float4 (&acc)[N][3], device const float *score, uint cap) {
    UNROLL for (uint n = 0; n < N; n++) {
        if (Guard && (j < g.first[n] || j > g.pos[n])) continue;
        UNROLL for (uint h = 0; h < 3; h++) {
            float e = exp(score[g.off[n] + (3 * g.kv + h) * cap + (j - g.first[n])] - top[n][h]);
            z[n][h] += e;
            acc[n][h] = fma(float4(e), v, acc[n][h]);
        }
    }
}

// Keys of this chain that some token sees. In the middle part every token sees every key.
#define WALK(CALL) \
    for (j = g.first[0] + sg; j < g.first[N - 1]; j += 8) { CALL(true); } \
    _Pragma("clang loop unroll_count(2)") for (; j <= g.pos[0]; j += 8) { CALL(false); } \
    for (; j <= g.pos[N - 1]; j += 8) { CALL(true); }
#define ROW ((g.global ? j : j % RING) * 8 + g.kv) * 32 + lane

template <uint N>
kernel void attention_shared(device const float4 *q [[buffer(0)]], device const ushort4 *K [[buffer(1)]],
                             device const ushort4 *V [[buffer(2)]], device const float *bias [[buffer(3)]],
                             device const float *sink [[buffer(4)]], device const float4 *gate [[buffer(5)]],
                             device float *score [[buffer(6)]], device float4 *out [[buffer(7)]],
                             constant AttnChunkArgs &a [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    Group<N> g;
    g.kv = group % 8; g.global = a.window == 0;
    uint block = group / 8, j;
    float4 qs[N][3], acc[N][3];
    float top[N][3], z[N][3];
    UNROLL for (uint n = 0; n < N; n++) {
        uint t = block / 8 * (8 * N) + block % 8 + 8 * n;
        g.pos[n] = a.pos + t; g.off[n] = t * a.stride;
        g.first[n] = a.window && g.pos[n] + 1 > a.window ? g.pos[n] + 1 - a.window : 0;
        UNROLL for (uint h = 0; h < 3; h++) {
            qs[n][h] = q[g.off[n] / 4 + (3 * g.kv + h) * 32 + lane];
            top[n][h] = -INFINITY; z[n][h] = 0; acc[n][h] = 0;
        }
    }
    threadgroup float tops[N][3][8], zs[N][3][8];
    threadgroup float4 accs[2][3][8][32];               // two tokens at a time: four would not fit in 32 KB

#define SCORE(GUARD) score_key<N, GUARD>(j, widen(K[ROW]), g, qs, top, bias, score, a.cap, lane)
    WALK(SCORE)
    if (lane == 0) UNROLL for (uint n = 0; n < N; n++) UNROLL for (uint h = 0; h < 3; h++) tops[n][h][sg] = top[n][h];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    UNROLL for (uint n = 0; n < N; n++) UNROLL for (uint h = 0; h < 3; h++)
        UNROLL for (uint i = 0; i < 8; i++) top[n][h] = max(top[n][h], tops[n][h][i]);

#define VALUE(GUARD) add_value<N, GUARD>(j, widen(V[ROW]), g, top, z, acc, score, a.cap)
    WALK(VALUE)
    if (lane == 0) UNROLL for (uint n = 0; n < N; n++) UNROLL for (uint h = 0; h < 3; h++) zs[n][h][sg] = z[n][h];

    UNROLL for (uint r = 0; r < N; r += 2) {
        UNROLL for (uint m = 0; m < 2; m++) UNROLL for (uint h = 0; h < 3; h++) accs[m][h][sg][lane] = acc[r + m][h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) UNROLL for (uint m = 0; m < 2; m++) UNROLL for (uint h = 0; h < 3; h++) {
            uint n = r + m, head = 3 * g.kv + h;
            float zz = 0; float4 aa = 0;
            UNROLL for (uint i = 0; i < 8; i++) { zz += zs[n][h][i]; aa += accs[m][h][i][lane]; }
            float open = sigmoid(top[n][h] + log(zz) - sink[g.off[n] + head]);
            float4 gg = gate[g.off[n] / 4 + head * 32 + lane], o = aa / zz * open;
            out[g.off[n] / 4 + head * 32 + lane] = float4(bf(o.x * sigmoid(gg.x)), bf(o.y * sigmoid(gg.y)),
                                                          bf(o.z * sigmoid(gg.z)), bf(o.w * sigmoid(gg.w)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define SHARED(NAME, N) template [[host_name(NAME)]] kernel void attention_shared<N>( \
    device const float4 *, device const ushort4 *, device const ushort4 *, device const float *, device const float *, \
    device const float4 *, device float *, device float4 *, constant AttnChunkArgs &, uint, uint, uint);
SHARED("attention_shared_2", 2)
SHARED("attention_shared_4", 4)
