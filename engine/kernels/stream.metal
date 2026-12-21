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

// (A1-A6) Softmax over stored blocks, 1..3 queries.
struct ResArgs { uint nsrc, nq; int add; uint src[6]; };
kernel void attn_res(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                     device float *out [[buffer(2)]], constant ResArgs &a [[buffer(3)]],
                     uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 part[8][6];
    for (uint n = 0; n < a.nsrc; n++) {
        bool plus = a.add >= 0 && n == a.nsrc - 1;
        float4 s = 0;
        for (uint c = tid; c < H; c += 256) {
            float x = R[a.src[n] * H + c] + (plus ? R[uint(a.add) * H + c] : 0.0f);
            s.x += x * x;
            for (uint q = 0; q < a.nq; q++) s[q + 1] += x * (Q[q * H + c] * (1.0f / 48.0f));  // sqrt(2304) = 48
        }
        s = simd_sum(s);
        if (simd_is_first()) part[sg][n] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r[6], e[3][6], z[3];
    for (uint n = 0; n < a.nsrc; n++) {
        float4 s = 0;
        for (uint i = 0; i < 8; i++) s += part[i][n];
        r[n] = 1.0f / sqrt(s.x / H + EPS);
        for (uint q = 0; q < a.nq; q++) e[q][n] = s[q + 1] * r[n];
    }
    for (uint q = 0; q < a.nq; q++) {
        float top = -INFINITY;
        for (uint n = 0; n < a.nsrc; n++) top = max(top, e[q][n]);
        z[q] = 0;
        for (uint n = 0; n < a.nsrc; n++) { e[q][n] = exp(e[q][n] - top); z[q] += e[q][n]; }
    }
    for (uint c = tid; c < H; c += 256) {
        float acc[3] = {0, 0, 0};
        for (uint n = 0; n < a.nsrc; n++) {
            bool plus = a.add >= 0 && n == a.nsrc - 1;
            float x = R[a.src[n] * H + c] + (plus ? R[uint(a.add) * H + c] : 0.0f);
            for (uint q = 0; q < a.nq; q++) acc[q] += (e[q][n] * r[n]) * x;
        }
        for (uint q = 0; q < a.nq; q++) out[q * H + c] = acc[q] / z[q];
    }
}

// (L4) first half: h = bf(down * [norm(d); norm(m)]).
kernel void controller_down(device const float *d [[buffer(0)]], device const float *m [[buffer(1)]],
                            device const ushort *W [[buffer(2)]], device float *h [[buffer(3)]],
                            uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 norms[8];
    threadgroup float part[8][64];
    float2 s = 0;
    for (uint c = tid; c < H; c += 256) s += float2(d[c] * d[c], m[c] * m[c]);
    s = simd_sum(s);
    if (simd_is_first()) norms[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint i = 0; i < 8; i++) s += norms[i];
    float2 r = 1.0f / sqrt(s / H + EPS);
    float nd[9], nm[9];
    for (uint i = 0; i < 9; i++) {
        uint c = tid + i * 256;
        nd[i] = bf(d[c] * r.x);
        nm[i] = bf(m[c] * r.y);
    }
    for (uint row = 0; row < 64; row++) {
        device const ushort *w = W + row * 2 * H;
        float acc = 0;
        for (uint i = 0; i < 9; i++) {
            uint c = tid + i * 256;
            acc += widen(w[c]) * nd[i] + widen(w[H + c]) * nm[i];
        }
        acc = simd_sum(acc);
        if (simd_is_first()) part[sg][row] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        float acc = 0;
        for (uint i = 0; i < 8; i++) acc += part[i][tid];
        h[tid] = bf(acc);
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
