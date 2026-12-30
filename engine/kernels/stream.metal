// Residual stream pieces: embedding, norms, attention residual, controllers, short convs.
#include "common.h"

// One row of a bf16 table per token: `stride` floats apart in the output. Grid: columns x tokens.
// The table of layer 0 keeps the gate before its sigmoid, which the output projection of a single token expects done.
struct LookupArgs { uint cols, stride, gateFrom, gateTo; };
kernel void lookup(device const ushort *table [[buffer(0)]], device const uint *ids [[buffer(1)]],
                   device float *out [[buffer(2)]], constant LookupArgs &a [[buffer(3)]],
                   uint2 g [[thread_position_in_grid]]) {
    float v = widen(table[ulong(ids[g.y]) * a.cols + g.x]);
    out[g.y * a.stride + g.x] = g.x >= a.gateFrom && g.x < a.gateTo ? sigmoid(v) : v;
}

// (E1) first half: widen one embedding row. The token id comes from the GPU.
kernel void embed(device const ushort *table [[buffer(0)]], device const uint *token [[buffer(1)]],
                  device float *out [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    out[c] = widen(table[ulong(token[0]) * H + c]);
}

inline float load(device const float *x, uint c) { return x[c]; }
inline float load(device const ushort *x, uint c) { return widen(x[c]); }
// RMSN(x; w) over H values, from floats or from a bf16 row.
template <typename Row>
inline void rms_norm_row(Row x, device const ushort *w, device float *y,
                         uint tid, uint sg, threadgroup float *part) {
    float xv[9], wv[9];
    float s = 0;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 9; k++) {
        uint c = tid + k * 256;
        float v = load(x, c);
        xv[k] = v;
        wv[k] = widen(w[c]);
        s = fma(v, v, s);
    }
    s = simd_sum(s);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint i = 0; i < 8; i++) s += part[i];
    float r = 1.0f / sqrt(s / H + EPS);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 9; k++) y[tid + k * 256] = bf(xv[k] * r * wv[k]);
}

kernel void rms_norm(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                     device float *y [[buffer(2)]], uint tid [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    rms_norm_row(x, w, y, tid, sg, part);
}

kernel void rms_norm_chunk(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                           device float *y [[buffer(2)]], constant uint &stride [[buffer(3)]],
                           uint2 g [[threadgroup_position_in_grid]], uint2 t [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    uint off = g.y * stride;
    rms_norm_row(x + off, w, y + off, t.x, sg, part);
}

// (E1) in one kernel: the embedding row of each token, normed. Grid: 1 x tokens.
kernel void embed_norm(device const ushort *table [[buffer(0)]], device const uint *ids [[buffer(1)]],
                       device const ushort *w [[buffer(2)]], device float *y [[buffer(3)]], constant uint &stride [[buffer(4)]],
                       uint2 g [[threadgroup_position_in_grid]], uint2 t [[thread_position_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    rms_norm_row(table + ulong(ids[g.y]) * H, w, y + g.y * stride, t.x, sg, part);
}

// (A1-A6) Softmax over stored blocks, 1..3 queries at once (lanes of a float3). 768 threads, 3 values each.
struct ResArgs { uint nsrc, nq; int add; uint src[6]; };
struct MixScratch {
    float4 part[24][5], e[5], p[5];
    float r[5];
    float3 z;
};

template <bool Messages>
inline void mix_sources(device const float *R, device const float *Q, device float *out, constant ResArgs &a,
                        uint tid, uint sg, threadgroup MixScratch &shared, threadgroup float2 *messages) {
    uint3 c = tid + uint3(0, 768, 1536);
    bool many = !Messages && a.nq == 3, two = Messages || a.nq >= 2;
    float3 q0 = float3(Q[c.x], Q[c.y], Q[c.z]), q1 = 0, q2 = 0;
    if (two) q1 = float3(Q[H + c.x], Q[H + c.y], Q[H + c.z]);
    if (many) q2 = float3(Q[2 * H + c.x], Q[2 * H + c.y], Q[2 * H + c.z]);
    threadgroup auto &part = shared.part;
    float3 x0, x1, x2, x3, x4;
#define LOADRES(N) \
    if ((N) < a.nsrc) { \
        device const float *s = R + a.src[N] * H; \
        float3 xv = float3(s[c.x], s[c.y], s[c.z]); \
        if (a.add >= 0 && (N) == a.nsrc - 1) { \
            device const float *t = R + uint(a.add) * H; \
            xv += float3(t[c.x], t[c.y], t[c.z]); \
        } \
        if ((N) == 0) x0 = xv; else if ((N) == 1) x1 = xv; else if ((N) == 2) x2 = xv; else if ((N) == 3) x3 = xv; else x4 = xv; \
        float4 sum = simd_sum(float4(dot(xv, xv), dot(xv, q0), dot(xv, q1), dot(xv, q2))); \
        if (simd_is_first()) part[sg][N] = sum; \
    }
    LOADRES(0) LOADRES(1) LOADRES(2) LOADRES(3) LOADRES(4)
#undef LOADRES
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup auto &rS = shared.r;
    threadgroup auto &eS = shared.e;
    if (tid < a.nsrc) {
        float4 sum = 0;
        for (uint i = 0; i < 24; i++) sum += part[i][tid];
        float r = 1.0f / sqrt(sum.x / H + EPS);
        rS[tid] = r;
        eS[tid] = float4(sum.y, sum.z, sum.w, 0.0f) * r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup auto &pS = shared.p;
    threadgroup auto &zS = shared.z;
    if (tid == 0) {
        if (many) {
            float3 e0, e1, e2, e3, e4, top = -INFINITY, z = 0;
#define LOADE3(N, EN) if ((N) < a.nsrc) { EN = eS[N].xyz; top = max(top, EN); }
            LOADE3(0, e0) LOADE3(1, e1) LOADE3(2, e2) LOADE3(3, e3) LOADE3(4, e4)
#undef LOADE3
#define PROB3(N, EN) if ((N) < a.nsrc) { float3 p = exp(EN - top); z += p; p *= rS[N]; pS[N] = float4(p, 0.0f); }
            PROB3(0, e0) PROB3(1, e1) PROB3(2, e2) PROB3(3, e3) PROB3(4, e4)
#undef PROB3
            zS = z;
        } else if (two) {
            float2 e0, e1, e2, e3, e4, top = -INFINITY, z = 0;
#define LOADE2(N, EN) if ((N) < a.nsrc) { EN = eS[N].xy; top = max(top, EN); }
            LOADE2(0, e0) LOADE2(1, e1) LOADE2(2, e2) LOADE2(3, e3) LOADE2(4, e4)
#undef LOADE2
#define PROB2(N, EN) if ((N) < a.nsrc) { float2 p = exp(EN - top); z += p; p *= rS[N]; pS[N] = float4(p.x, p.y, 0.0f, 0.0f); }
            PROB2(0, e0) PROB2(1, e1) PROB2(2, e2) PROB2(3, e3) PROB2(4, e4)
#undef PROB2
            zS = float3(z.x, z.y, 1.0f);
        } else {
            float e0, e1, e2, e3, e4, top = -INFINITY, z = 0;
#define LOADE1(N, EN) if ((N) < a.nsrc) { EN = eS[N].x; top = max(top, EN); }
            LOADE1(0, e0) LOADE1(1, e1) LOADE1(2, e2) LOADE1(3, e3) LOADE1(4, e4)
#undef LOADE1
#define PROB1(N, EN) if ((N) < a.nsrc) { float p = exp(EN - top); z += p; p *= rS[N]; pS[N] = float4(p, 0.0f, 0.0f, 0.0f); }
            PROB1(0, e0) PROB1(1, e1) PROB1(2, e2) PROB1(3, e3) PROB1(4, e4)
#undef PROB1
            zS = float3(z, 1.0f, 1.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (many) {
        float3 o0 = 0, o1 = 0, o2 = 0;
#define ACC3(N, XN) if ((N) < a.nsrc) { float3 p = pS[N].xyz; o0 = fma(float3(p.x), XN, o0); o1 = fma(float3(p.y), XN, o1); o2 = fma(float3(p.z), XN, o2); }
        ACC3(0, x0) ACC3(1, x1) ACC3(2, x2) ACC3(3, x3) ACC3(4, x4)
#undef ACC3
        for (uint i = 0; i < 3; i++) {
            out[c[i]] = divide(o0[i], zS.x, 1.0f / zS.x);
            out[H + c[i]] = divide(o1[i], zS.y, 1.0f / zS.y);
            out[2 * H + c[i]] = divide(o2[i], zS.z, 1.0f / zS.z);
        }
    } else if (two) {
        float3 o0 = 0, o1 = 0;
#define ACC2(N, XN) if ((N) < a.nsrc) { float2 p = pS[N].xy; o0 = fma(float3(p.x), XN, o0); o1 = fma(float3(p.y), XN, o1); }
        ACC2(0, x0) ACC2(1, x1) ACC2(2, x2) ACC2(3, x3) ACC2(4, x4)
#undef ACC2
        for (uint i = 0; i < 3; i++) {
            float2 v = float2(divide(o0[i], zS.x, 1.0f / zS.x), divide(o1[i], zS.y, 1.0f / zS.y));
            out[c[i]] = v.x;
            out[H + c[i]] = v.y;
            if (Messages) messages[c[i]] = v;
        }
    } else {
        float3 o0 = 0;
#define ACC1(N, XN) if ((N) < a.nsrc) o0 = fma(float3(pS[N].x), XN, o0);
        ACC1(0, x0) ACC1(1, x1) ACC1(2, x2) ACC1(3, x3) ACC1(4, x4)
#undef ACC1
        for (uint i = 0; i < 3; i++) out[c[i]] = divide(o0[i], zS.x, 1.0f / zS.x);
    }
}

kernel void attn_res(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                     device float *out [[buffer(2)]], constant ResArgs &a [[buffer(3)]],
                     uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup MixScratch shared;
    mix_sources<false>(R, Q, out, a, tid, sg, shared, nullptr);
}

// (L4) [norm(d); norm(m)], the input of the controller's down matrix.
inline void pair_norm_row(device const float *d, device const float *m, device float *n,
                          uint tid, uint sg, threadgroup float2 *part) {
    float dv[9], mv[9];
    float2 s = 0;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 9; k++) {
        uint c = tid + k * 256;
        float a = d[c], b = m[c];
        dv[k] = a; mv[k] = b;
        s += float2(a * a, b * b);
    }
    s = simd_sum(s);
    if (simd_is_first()) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint i = 0; i < 8; i++) s += part[i];
    float2 r = 1.0f / sqrt(s / H + EPS);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 9; k++) {
        uint c = tid + k * 256;
        n[c] = bf(dv[k] * r.x);
        n[H + c] = bf(mv[k] * r.y);
    }
}

kernel void pair_norm(device const float *d [[buffer(0)]], device const float *m [[buffer(1)]],
                      device float *n [[buffer(2)]], uint tid [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 part[8];
    pair_norm_row(d, m, n, tid, sg, part);
}

kernel void pair_norm_chunk(device const float *d [[buffer(0)]], device const float *m [[buffer(1)]],
                            device float *n [[buffer(2)]], constant uint &stride [[buffer(3)]],
                            uint2 g [[threadgroup_position_in_grid]], uint2 t [[thread_position_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 part[8];
    uint off = g.y * stride;
    pair_norm_row(d + off, m + off, n + off, t.x, sg, part);
}

// (L4) second half: (1 - tanh(forget h)) d + tanh(gain h) m.
kernel void controller_up(device const float *d [[buffer(0)]], device const float *m [[buffer(1)]],
                          device const float *h [[buffer(2)]], device const ushort *gain [[buffer(3)]],
                          device const ushort *forget [[buffer(4)]], device float *out [[buffer(5)]],
                          uint c [[thread_position_in_grid]]) {
    float g = 0, f = 0;
    device const ushort4 *gp = (device const ushort4 *)(gain + c * 64);
    device const ushort4 *fp = (device const ushort4 *)(forget + c * 64);
    device const float4 *hp = (device const float4 *)h;
    #pragma clang loop unroll_count(8)
    for (uint j = 0; j < 16; j++) {
        float4 gv = widen(gp[j]), fv = widen(fp[j]), hv = hp[j];
        g = fma(gv.x, hv.x, g); f = fma(fv.x, hv.x, f);
        g = fma(gv.y, hv.y, g); f = fma(fv.y, hv.y, f);
        g = fma(gv.z, hv.z, g); f = fma(fv.z, hv.z, f);
        g = fma(gv.w, hv.w, g); f = fma(fv.w, hv.w, f);
    }
    out[c] = fma(1.0f - tanh(f), d[c], tanh(g) * m[c]);
}

// (L7) Static short conv over a chunk of tokens, `stride` floats apart. Thread i is channel i % H of token i / H.
// hist holds earlier inputs by position, at least the last 4; unwritten slots are 0.
struct ChunkArgs { uint pos, stride, tokens; };
inline float conv_chunk(device const float *x, device const float *hist, float4 w, uint pos, uint stride, uint t, uint c) {
    float past[4];
    for (uint lag = 1; lag < 4; lag++)
        past[lag] = lag <= t ? x[(t - lag) * stride + c] : hist[((pos + t - lag) % PAST) * H + c];
    float now = x[t * stride + c];
    float acc = conv4(w, past[3], past[2], past[1], now);
    return bf(by_root5(acc + now));
}
kernel void conv_static(device const float *x [[buffer(0)]], device const float *hist [[buffer(1)]],
                        device const ushort4 *w [[buffer(2)]], device float *y [[buffer(3)]],
                        constant ChunkArgs &a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint t = i / H, c = i % H;
    y[t * a.stride + c] = conv_chunk(x, hist, widen(w[c]), a.pos, a.stride, t, c);
}

// Keep the chunk's last conv inputs for the next chunk or token. Runs after every reader of the ring.
struct SaveArgs { uint pos, stride, tokens, width; };
kernel void save_history(device const float *x [[buffer(0)]], device float *hist [[buffer(1)]],
                         constant SaveArgs &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint t = a.tokens - 1 - i / a.width, c = i % a.width;
    hist[((a.pos + t) % PAST) * H + c] = x[t * a.stride + c];
}

// Chunk form of the epilogue below, in two steps: sum the expert rows, then conv and residual update.
inline void sum_experts_row(device const float *rows, device float *moe, uint c) {
    float now = 0;
    for (uint k = 0; k < 8; k++) now += rows[k * H + c];
    moe[c] = now;
}
kernel void sum_experts(device const float *rows [[buffer(0)]], device float *moe [[buffer(1)]],
                        uint c [[thread_position_in_grid]]) {
    sum_experts_row(rows, moe, c);
}

kernel void sum_experts_chunk(device const float *rows [[buffer(0)]], device float *moe [[buffer(1)]],
                              constant uint &stride [[buffer(2)]], uint2 i [[thread_position_in_grid]]) {
    uint off = i.y * stride;
    sum_experts_row(rows + off, moe + off, i.x);
}

struct ResidualArgs { uint pos, stride, tokens, boundary; };
kernel void residual(device const float *moe [[buffer(0)]], device const float *hist [[buffer(1)]],
                     device const ushort4 *w [[buffer(2)]], device const float *P [[buffer(3)]],
                     device const float *A [[buffer(4)]], device float *next [[buffer(5)]],
                     constant ResidualArgs &a [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint t = i / H, c = i % H, j = t * a.stride + c;
    float f = conv_chunk(moe, hist, widen(w[c]), a.pos, a.stride, t, c);
    next[j] = a.boundary ? bf(A[j] + f) : bf(P[j] + A[j] + f);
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
    hist[(a.pos % PAST) * H + c] = now;
    float acc = conv4(t, hist[((a.pos - 3) % PAST) * H + c], hist[((a.pos - 2) % PAST) * H + c],
                      hist[((a.pos - 1) % PAST) * H + c], now);
    float f = bf(by_root5(acc + now));
    F[c] = f;
    next[c] = a.boundary ? bf(A[c] + f) : bf(P[c] + A[c] + f);
}

// (A1-A6) One query. Keep the full precision mix for the following normalization.
struct SingleScratch {
    float4 part[24][6];
    float r[5], z;
    float2 e[5], p[5];
};

inline void mix_single(device const float *R, device const float *Q, constant ResArgs &a,
                       uint tid, uint sg, threadgroup SingleScratch &shared, threadgroup float *uS) {
    uint3 c = tid + uint3(0, 768, 1536);
    float3 q0 = float3(Q[c.x], Q[c.y], Q[c.z]);
    threadgroup auto &part = shared.part;
    float3 x0, x1, x2, x3, x4;
#define LOADN(N) \
    if ((N) < a.nsrc) { \
        device const float *s = R + a.src[N] * H; \
        float3 xv = float3(s[c.x], s[c.y], s[c.z]); \
        if (a.add >= 0 && (N) == a.nsrc - 1) { \
            device const float *t = R + uint(a.add) * H; \
            xv += float3(t[c.x], t[c.y], t[c.z]); \
        } \
        if ((N) == 0) x0 = xv; else if ((N) == 1) x1 = xv; else if ((N) == 2) x2 = xv; else if ((N) == 3) x3 = xv; else x4 = xv; \
        float4 sum = simd_sum(float4(dot(xv, xv), dot(xv, q0), 0.0f, 0.0f)); \
        if (simd_is_first()) part[sg][N] = sum; \
    }
    LOADN(0) LOADN(1) LOADN(2) LOADN(3) LOADN(4)
#undef LOADN
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup auto &rS = shared.r;
    threadgroup auto &eS = shared.e;
    if (tid < a.nsrc) {
        float4 sum = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 24; i++) sum += part[i][tid];
        float r = 1.0f / sqrt(sum.x / H + EPS);
        rS[tid] = r;
        eS[tid] = float2(sum.y, 0.0f) * r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup auto &pS = shared.p;
    threadgroup auto &zS = shared.z;
    if (tid == 0) {
        float e0, e1, e2, e3, e4, top = -INFINITY, z = 0;
#define LOADEN(N, EN) if ((N) < a.nsrc) { EN = eS[N].x; top = max(top, EN); }
        LOADEN(0, e0) LOADEN(1, e1) LOADEN(2, e2) LOADEN(3, e3) LOADEN(4, e4)
#undef LOADEN
#define PROBN(N, EN) if ((N) < a.nsrc) { float p = exp(EN - top); z += p; p *= rS[N]; pS[N] = float2(p, 0.0f); }
        PROBN(0, e0) PROBN(1, e1) PROBN(2, e2) PROBN(3, e3) PROBN(4, e4)
#undef PROBN
        zS = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float3 o0 = 0;
#define ACCN(N, XN) if ((N) < a.nsrc) o0 = fma(float3(pS[N].x), XN, o0);
    ACCN(0, x0) ACCN(1, x1) ACCN(2, x2) ACCN(3, x3) ACCN(4, x4)
#undef ACCN
    uS[c.x] = divide(o0.x, zS, 1.0f / zS);
    uS[c.y] = divide(o0.y, zS, 1.0f / zS);
    uS[c.z] = divide(o0.z, zS, 1.0f / zS);
}

kernel void attn_res_norm(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                          device const ushort *w [[buffer(2)]], device float *out [[buffer(3)]],
                          constant ResArgs &a [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup SingleScratch shared;
    threadgroup float uS[H];
    mix_single(R, Q, a, tid, sg, shared, uS);
    threadgroup float partN[8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float uv[9], wv[9];
    if (tid < 256) {
        float s = 0;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 9; k++) {
            uint cc = tid + k * 256;
            float v = uS[cc];
            uv[k] = v;
            wv[k] = widen(w[cc]);
            s = fma(v, v, s);
        }
        s = simd_sum(s);
        if (simd_is_first()) partN[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
        float s = 0;
        for (uint i = 0; i < 8; i++) s += partN[i];
        float rst = 1.0f / sqrt(s / H + EPS);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 9; k++) out[tid + k * 256] = bf(uv[k] * rst * wv[k]);
    }
}

// (L4) The halves of pair_norm are independent. The rounding witnesses
// require a separate multiply and add here, unlike RMS norm's explicit FMA.
template <typename T>
inline void normalize_half(threadgroup const T *row, threadgroup T *part, thread T *values, uint tid, uint sg) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
        #pragma clang fp contract(off)
        T sum = 0;
        UNROLL for (uint k = 0; k < 9; k++) {
            T v = row[tid + k * 256];
            values[k] = v;
            sum += v * v;
        }
        sum = simd_sum(sum);
        if (simd_is_first()) part[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
        T sum = 0;
        for (uint i = 0; i < 8; i++) sum += part[i];
        T gain = 1.0f / sqrt(sum / H + EPS);
        UNROLL for (uint k = 0; k < 9; k++) values[k] *= gain;
    }
}

// The up projection still needs the unnormalized stream. Local attention
// shares it across attention, key and value controllers. MLP has its own.
struct PairArgs { ResArgs mix; uint controller; };
kernel void attn_res_pair(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                          device float *out [[buffer(2)]], device float *pair [[buffer(3)]],
                          constant PairArgs &a [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup SingleScratch shared;
    threadgroup float row[H], part[8];
    mix_single(R, Q, a.mix, tid, sg, shared, row);
    for (uint c = tid; c < H; c += 768) out[c] = row[c];
    float values[9];
    normalize_half(row, part, values, tid, sg);
    if (tid < 256) {
        UNROLL for (uint k = 0; k < 9; k++) {
            uint c = tid + k * 256;
            float v = bf(values[k]);
            pair[2 * a.controller * H + c] = v;
            if (a.controller == 0) {
                pair[4 * H + c] = v;
                pair[6 * H + c] = v;
            }
        }
    }
}

// The host binds pair at the first message half. The next message is
// two rows later, past the next controller's stream half.
kernel void message_pair(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                         device float *out [[buffer(2)]], device float *pair [[buffer(3)]],
                         constant ResArgs &a [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup MixScratch shared;
    threadgroup float2 rows[H], part[8];
    mix_sources<true>(R, Q, out, a, tid, sg, shared, rows);
    float2 values[9];
    normalize_half(rows, part, values, tid, sg);
    if (tid < 256) {
        UNROLL for (uint k = 0; k < 9; k++) {
            uint c = tid + k * 256;
            pair[c] = bf(values[k].x);
            pair[2 * H + c] = bf(values[k].y);
        }
    }
}
