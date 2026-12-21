// Residual stream pieces: embedding, norms, attention residual, controllers, short convs.
#include "common.h"

// (E1) first half: widen one embedding row. The token id comes from the GPU.
kernel void embed(device const ushort *table [[buffer(0)]], device const uint *token [[buffer(1)]],
                  device float *out [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    out[c] = widen(table[ulong(token[0]) * H + c]);
}

// RMSN(x; w) over H values.
kernel void rms_norm(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                     device float *y [[buffer(2)]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    float s = 0;
    for (uint c = tid; c < H; c += 256) s += x[c] * x[c];
    s = simd_sum(s);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint i = 0; i < 8; i++) s += part[i];
    float r = 1.0f / sqrt(s / H + EPS);
    for (uint c = tid; c < H; c += 256) y[c] = bf(x[c] * r * widen(w[c]));
}

// (A1-A6) Softmax over stored blocks, 1..3 queries at once (lanes of a float3). 768 threads, 3 values each.
struct ResArgs { uint nsrc, nq; int add; uint src[6]; };
kernel void attn_res(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                     device float *out [[buffer(2)]], constant ResArgs &a [[buffer(3)]],
                     uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint3 c = tid + uint3(0, 768, 1536);
    bool many = a.nq == 3, two = a.nq >= 2;
    float3 q0 = float3(Q[c.x], Q[c.y], Q[c.z]) / 48.0f, q1 = 0, q2 = 0;  // sqrt(2304) = 48
    if (two) q1 = float3(Q[H + c.x], Q[H + c.y], Q[H + c.z]) / 48.0f;
    if (many) q2 = float3(Q[2 * H + c.x], Q[2 * H + c.y], Q[2 * H + c.z]) / 48.0f;
    threadgroup float4 part[24][5];
    float3 x[5];
    for (uint n = 0; n < a.nsrc; n++) {
        device const float *s = R + a.src[n] * H;
        x[n] = float3(s[c.x], s[c.y], s[c.z]);
        if (a.add >= 0 && n == a.nsrc - 1) {
            device const float *t = R + uint(a.add) * H;
            x[n] += float3(t[c.x], t[c.y], t[c.z]);
        }
        float4 sum = simd_sum(float4(dot(x[n], x[n]), dot(x[n], q0), dot(x[n], q1), dot(x[n], q2)));
        if (simd_is_first()) part[sg][n] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r[5];
    float3 e[5], top = -INFINITY, z = 0;
    for (uint n = 0; n < a.nsrc; n++) {
        float4 sum = 0;
        for (uint i = 0; i < 24; i++) sum += part[i][n];
        r[n] = 1.0f / sqrt(sum.x / H + EPS);
        e[n] = sum.yzw * r[n];
        top = max(top, e[n]);
    }
    float3 o0 = 0, o1 = 0, o2 = 0;
    for (uint n = 0; n < a.nsrc; n++) {
        float3 p = exp(e[n] - top);
        z += p;
        p *= r[n];
        o0 += p.x * x[n];
        o1 += p.y * x[n];
        o2 += p.z * x[n];
    }
    for (uint i = 0; i < 3; i++) {
        out[c[i]] = o0[i] / z.x;
        if (two) out[H + c[i]] = o1[i] / z.y;
        if (many) out[2 * H + c[i]] = o2[i] / z.z;
    }
}

// (L4) [norm(d); norm(m)], the input of the controller's down matrix.
kernel void pair_norm(device const float *d [[buffer(0)]], device const float *m [[buffer(1)]],
                      device float *n [[buffer(2)]], uint tid [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 part[8];
    float2 s = 0;
    for (uint c = tid; c < H; c += 256) s += float2(d[c] * d[c], m[c] * m[c]);
    s = simd_sum(s);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint i = 0; i < 8; i++) s += part[i];
    float2 r = 1.0f / sqrt(s / H + EPS);
    for (uint c = tid; c < H; c += 256) {
        n[c] = bf(d[c] * r.x);
        n[H + c] = bf(m[c] * r.y);
    }
}

// (L4) second half: (1 - tanh(forget h)) d + tanh(gain h) m.
kernel void controller_up(device const float *d [[buffer(0)]], device const float *m [[buffer(1)]],
                          device const float *h [[buffer(2)]], device const ushort *gain [[buffer(3)]],
                          device const ushort *forget [[buffer(4)]], device float *out [[buffer(5)]],
                          uint c [[thread_position_in_grid]]) {
    float g = 0, f = 0;
    for (uint i = 0; i < 64; i++) {
        g += widen(gain[c * 64 + i]) * h[i];
        f += widen(forget[c * 64 + i]) * h[i];
    }
    out[c] = (1.0f - tanh(f)) * d[c] + tanh(g) * m[c];
}

// (L7) Static short conv. hist is a ring of the last 4 inputs; unwritten slots are 0.
kernel void conv_static(device const float *x [[buffer(0)]], device float *hist [[buffer(1)]],
                        device const ushort4 *w [[buffer(2)]], device float *y [[buffer(3)]],
                        constant uint &pos [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    float4 t = widen(w[c]);
    float now = x[c];
    hist[(pos & 3) * H + c] = now;
    float acc = t.x * hist[((pos + 1) & 3) * H + c] + t.y * hist[((pos + 2) & 3) * H + c]
              + t.z * hist[((pos + 3) & 3) * H + c] + t.w * now;
    y[c] = bf((acc + now) / sqrt(5.0f));
}

// (L26-L28) Sum the 8 expert rows, short conv, residual update.
struct EndArgs { uint pos, boundary; };
kernel void epilogue(device const float *rows [[buffer(0)]], device float *hist [[buffer(1)]],
                     device const ushort4 *w [[buffer(2)]], device const float *P [[buffer(3)]],
                     device const float *A [[buffer(4)]], device float *next [[buffer(5)]],
                     device float *moe [[buffer(6)]], device float *F [[buffer(7)]],
                     constant EndArgs &a [[buffer(8)]], uint c [[thread_position_in_grid]]) {
    float now = 0;
    for (uint k = 0; k < 8; k++) now += rows[k * H + c];
    moe[c] = now;
    float4 t = widen(w[c]);
    hist[(a.pos & 3) * H + c] = now;
    float acc = t.x * hist[((a.pos + 1) & 3) * H + c] + t.y * hist[((a.pos + 2) & 3) * H + c]
              + t.z * hist[((a.pos + 3) & 3) * H + c] + t.w * now;
    float f = bf((acc + now) / sqrt(5.0f));
    F[c] = f;
    next[c] = a.boundary ? bf(A[c] + f) : bf(P[c] + A[c] + f);
}

// Fused attn_res (one query) + rms_norm. 768 threads compute the attn_res output into shared u,
// then threads 0..255 reproduce rms_norm's exact sum order/product and write the bf16-rounded
// normalized output. Saves one barrier + one norm kernel + global u write/read on no-bank visits.
kernel void attn_res_norm(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                          device const ushort *w [[buffer(2)]], device float *out [[buffer(3)]],
                          constant ResArgs &a [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    uint3 c = tid + uint3(0, 768, 1536);
    float3 q0 = float3(Q[c.x], Q[c.y], Q[c.z]) / 48.0f;
    threadgroup float4 part[24][6];
    float3 x[5];
    for (uint n = 0; n < a.nsrc; n++) {
        device const float *s = R + a.src[n] * H;
        x[n] = float3(s[c.x], s[c.y], s[c.z]);
        if (a.add >= 0 && n == a.nsrc - 1) {
            device const float *t = R + uint(a.add) * H;
            x[n] += float3(t[c.x], t[c.y], t[c.z]);
        }
        float4 sum = simd_sum(float4(dot(x[n], x[n]), dot(x[n], q0), 0.0f, 0.0f));
        if (simd_is_first()) part[sg][n] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r[5];
    float3 e[5], top = -INFINITY, z = 0;
    for (uint n = 0; n < a.nsrc; n++) {
        float4 sum = 0;
        for (uint i = 0; i < 24; i++) sum += part[i][n];
        r[n] = 1.0f / sqrt(sum.x / H + EPS);
        e[n] = sum.y * r[n];
        top = max(top, e[n]);
    }
    float3 o0 = 0;
    for (uint n = 0; n < a.nsrc; n++) {
        float3 p = exp(e[n] - top);
        z += p;
        p *= r[n];
        o0 += p.x * x[n];
    }
    threadgroup float uS[H];
    uS[c.x] = o0.x / z.x;
    uS[c.y] = o0.y / z.x;
    uS[c.z] = o0.z / z.x;
    threadgroup float partN[8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
        float s = 0;
        for (uint cc = tid; cc < H; cc += 256) s += uS[cc] * uS[cc];
        s = simd_sum(s);
        if (simd_is_first()) partN[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
        float s = 0;
        for (uint i = 0; i < 8; i++) s += partN[i];
        float rst = 1.0f / sqrt(s / H + EPS);
        for (uint cc = tid; cc < H; cc += 256) out[cc] = bf(uS[cc] * rst * widen(w[cc]));
    }
}
