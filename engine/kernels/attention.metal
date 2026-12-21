// Attention for one new token: K/V conv and clip, Q and bias, then the 24 heads.
#include "common.h"

constant float QK_LIMIT = 22.627416997969522f, REL_LIMIT = 8.0f;

inline float clip_gain(float ss, float limit) { return min(1.0f, limit / (sqrt(ss) + EPS)); }

// (L7, L8, L11, L12) One threadgroup per KV head, 128 threads. Writes the cache row of this token.
struct KVArgs { uint pos, dynamic; };
kernel void kv_store(device const float *kraw [[buffer(0)]], device const float *vraw [[buffer(1)]],
                     device float *khist [[buffer(2)]], device float *vhist [[buffer(3)]],
                     device const ushort *kw [[buffer(4)]], device const ushort *vw [[buffer(5)]],
                     device const float *ktap [[buffer(6)]], device const float *vtap [[buffer(7)]],
                     device ushort *K [[buffer(8)]], device ushort *V [[buffer(9)]],
                     constant KVArgs &a [[buffer(10)]], uint head [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint c = head * 128 + tid;
    float2 now = float2(kraw[c], vraw[c]), acc = 0;
    khist[(a.pos & 3) * H + c] = now.x;
    vhist[(a.pos & 3) * H + c] = now.y;
    for (uint i = 0; i < 4; i++) {
        uint lag = a.dynamic ? i : 3 - i;
        float2 x = lag == 0 ? now : float2(khist[((a.pos - lag) & 3) * H + c], vhist[((a.pos - lag) & 3) * H + c]);
        float2 w = a.dynamic
            ? float2(widen(kw[lag * 1024 + c]) + ktap[head * 4 + lag], widen(vw[lag * 1024 + c]) + vtap[head * 4 + lag])
            : float2(widen(kw[c * 4 + i]), widen(vw[c * 4 + i]));
        acc += w * x;
    }
    float2 y = (acc + now) / (a.dynamic ? 3.0f : sqrt(5.0f));
    y = float2(bf(y.x), bf(y.y));
    threadgroup float2 part[4];
    float2 s = simd_sum(y * y);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = part[0] + part[1] + part[2] + part[3];
    K[a.pos * 1024 + c] = bf_bits(y.x * clip_gain(s.x, QK_LIMIT));
    V[a.pos * 1024 + c] = bf_bits(y.y * (1.0f / sqrt(s.y / 128 + EPS)));
}

// (L9, L10, L13, L14) One threadgroup per query head, 128 threads. Only distances up to pos exist.
struct QueryArgs { float tau; uint pos; };
kernel void query(device const float *qraw [[buffer(0)]], device const float *rel [[buffer(1)]],
                  device const ushort *qscale [[buffer(2)]], device const ushort *rscale [[buffer(3)]],
                  device const ushort *proj [[buffer(4)]], device float *q [[buffer(5)]],
                  device float *bias [[buffer(6)]], constant QueryArgs &a [[buffer(7)]],
                  uint head [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]]) {
    float tau = a.tau;
    uint c = head * 128 + tid;
    float x = qraw[c] * widen(qscale[c]);
    threadgroup float part[4];
    float s = simd_sum(x * x);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = part[0] + part[1] + part[2] + part[3];
    x = bf(x * clip_gain(s, QK_LIMIT));
    q[c] = tau > 0 ? bf(x * tau) : x;

    float r[16];
    s = 0;
    for (uint d = 0; d < 16; d++) { r[d] = rel[head * 16 + d] * widen(rscale[head * 16 + d]); s += r[d] * r[d]; }
    float gain = clip_gain(s, REL_LIMIT);
    for (uint d = 0; d < 16; d++) { r[d] = bf(r[d] * gain); r[d] = tau > 0 ? bf(r[d] * tau) : r[d]; }
    for (uint dist = tid; dist <= min(a.pos, 1023u); dist += 128) {
        float b = 0;
        for (uint d = 0; d < 16; d++) b += r[d] * widen(proj[d * 1024 + dist]);
        bias[head * 1024 + dist] = bf(b);
    }
}

// (L15-L17) One threadgroup per head, 8 simdgroups, each takes every 8th key.
struct AttnArgs { uint pos, first, cap; };
kernel void attention(device const float4 *q [[buffer(0)]], device const ushort4 *K [[buffer(1)]],
                      device const ushort4 *V [[buffer(2)]], device const float *bias [[buffer(3)]],
                      device const float *sink [[buffer(4)]], device const float4 *gate [[buffer(5)]],
                      device float *score [[buffer(6)]], device float4 *out [[buffer(7)]],
                      constant AttnArgs &a [[buffer(8)]], uint head [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint kv = head / 3;
    float4 qv = q[head * 32 + lane];
    device float *mine = score + ulong(head) * a.cap;
    threadgroup float tops[8], zs[8];
    threadgroup float4 accs[8][32];
    float top = -INFINITY;
    for (uint j = a.first + sg; j <= a.pos; j += 8) {
        float s = simd_sum(dot(qv, widen(K[(j * 8 + kv) * 32 + lane]))) / sqrt(128.0f);
        uint dist = a.pos - j;
        if (dist < 1024) s += bias[head * 1024 + dist];
        if (lane == 0) mine[j - a.first] = s;
        top = max(top, s);
    }
    if (lane == 0) tops[sg] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) top = max(top, tops[i]);
    float z = 0;
    float4 acc = 0;
    for (uint j = a.first + sg; j <= a.pos; j += 8) {
        float e = exp(mine[j - a.first] - top);
        z += e;
        acc += e * widen(V[(j * 8 + kv) * 32 + lane]);
    }
    if (lane == 0) zs[sg] = z;
    accs[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    z = 0;
    acc = 0;
    for (uint i = 0; i < 8; i++) { z += zs[i]; acc += accs[i][lane]; }
    float open = sigmoid(top + log(z) - sink[head]);
    float4 g = gate[head * 32 + lane], o = acc / z * open;
    out[head * 32 + lane] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                                   bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}
