// Standalone paired probe: old single-threadgroup attn_res / attn_res_norm
// versus 3-threadgroup variants that repeat the full reduction/softmax phase
// identically in each group and write one 768-channel output band each.
// Old kernels are copied from engine/kernels/stream.metal (2026-12-22 main).
#include <metal_stdlib>
using namespace metal;

constant uint H = 2304;
constant float EPS = 1e-6f;

inline float widen(ushort b) { return as_type<float>(uint(b) << 16); }
inline ushort bf_bits(float x) {
    uint u = as_type<uint>(x);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf(float x) { return widen(bf_bits(x)); }

struct ResArgs { uint nsrc, nq; int add; uint src[6]; };

// ---- old attn_res: one 768-thread group ----
kernel void attn_res_old(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                     device float *out [[buffer(2)]], constant ResArgs &a [[buffer(3)]],
                     uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint3 c = tid + uint3(0, 768, 1536);
    bool many = a.nq == 3, two = a.nq >= 2;
    float3 q0 = float3(Q[c.x], Q[c.y], Q[c.z]) / 48.0f, q1 = 0, q2 = 0;
    if (two) q1 = float3(Q[H + c.x], Q[H + c.y], Q[H + c.z]) / 48.0f;
    if (many) q2 = float3(Q[2 * H + c.x], Q[2 * H + c.y], Q[2 * H + c.z]) / 48.0f;
    threadgroup float4 part[24][5];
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
    threadgroup float rS[5];
    threadgroup float4 eS[5];
    if (tid < a.nsrc) {
        float4 sum = 0;
        for (uint i = 0; i < 24; i++) sum += part[i][tid];
        float r = 1.0f / sqrt(sum.x / H + EPS);
        rS[tid] = r;
        eS[tid] = float4(sum.y, sum.z, sum.w, 0.0f) * r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float4 pS[5];
    threadgroup float3 zS;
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
            out[c[i]] = o0[i] / zS.x;
            out[H + c[i]] = o1[i] / zS.y;
            out[2 * H + c[i]] = o2[i] / zS.z;
        }
    } else if (two) {
        float3 o0 = 0, o1 = 0;
#define ACC2(N, XN) if ((N) < a.nsrc) { float2 p = pS[N].xy; o0 = fma(float3(p.x), XN, o0); o1 = fma(float3(p.y), XN, o1); }
        ACC2(0, x0) ACC2(1, x1) ACC2(2, x2) ACC2(3, x3) ACC2(4, x4)
#undef ACC2
        for (uint i = 0; i < 3; i++) {
            out[c[i]] = o0[i] / zS.x;
            out[H + c[i]] = o1[i] / zS.y;
        }
    } else {
        float3 o0 = 0;
#define ACC1(N, XN) if ((N) < a.nsrc) o0 = fma(float3(pS[N].x), XN, o0);
        ACC1(0, x0) ACC1(1, x1) ACC1(2, x2) ACC1(3, x3) ACC1(4, x4)
#undef ACC1
        for (uint i = 0; i < 3; i++) out[c[i]] = o0[i] / zS.x;
    }
}

// ---- new attn_res: 3 groups, each repeats the full reduction/softmax and
// writes one 768-channel band (g=0 -> tid, g=1 -> tid+768, g=2 -> tid+1536).
kernel void attn_res_new3(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                     device float *out [[buffer(2)]], constant ResArgs &a [[buffer(3)]],
                     uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint g [[threadgroup_position_in_grid]]) {
    uint3 c = tid + uint3(0, 768, 1536);
    bool many = a.nq == 3, two = a.nq >= 2;
    float3 q0 = float3(Q[c.x], Q[c.y], Q[c.z]) / 48.0f, q1 = 0, q2 = 0;
    if (two) q1 = float3(Q[H + c.x], Q[H + c.y], Q[H + c.z]) / 48.0f;
    if (many) q2 = float3(Q[2 * H + c.x], Q[2 * H + c.y], Q[2 * H + c.z]) / 48.0f;
    threadgroup float4 part[24][5];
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
    threadgroup float rS[5];
    threadgroup float4 eS[5];
    if (tid < a.nsrc) {
        float4 sum = 0;
        for (uint i = 0; i < 24; i++) sum += part[i][tid];
        float r = 1.0f / sqrt(sum.x / H + EPS);
        rS[tid] = r;
        eS[tid] = float4(sum.y, sum.z, sum.w, 0.0f) * r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float4 pS[5];
    threadgroup float3 zS;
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
        if (g == 0) {
            out[c.x] = o0.x / zS.x; out[H + c.x] = o1.x / zS.y; out[2 * H + c.x] = o2.x / zS.z;
        } else if (g == 1) {
            out[c.y] = o0.y / zS.x; out[H + c.y] = o1.y / zS.y; out[2 * H + c.y] = o2.y / zS.z;
        } else {
            out[c.z] = o0.z / zS.x; out[H + c.z] = o1.z / zS.y; out[2 * H + c.z] = o2.z / zS.z;
        }
    } else if (two) {
        float3 o0 = 0, o1 = 0;
#define ACC2(N, XN) if ((N) < a.nsrc) { float2 p = pS[N].xy; o0 = fma(float3(p.x), XN, o0); o1 = fma(float3(p.y), XN, o1); }
        ACC2(0, x0) ACC2(1, x1) ACC2(2, x2) ACC2(3, x3) ACC2(4, x4)
#undef ACC2
        if (g == 0) {
            out[c.x] = o0.x / zS.x; out[H + c.x] = o1.x / zS.y;
        } else if (g == 1) {
            out[c.y] = o0.y / zS.x; out[H + c.y] = o1.y / zS.y;
        } else {
            out[c.z] = o0.z / zS.x; out[H + c.z] = o1.z / zS.y;
        }
    } else {
        float3 o0 = 0;
#define ACC1(N, XN) if ((N) < a.nsrc) o0 = fma(float3(pS[N].x), XN, o0);
        ACC1(0, x0) ACC1(1, x1) ACC1(2, x2) ACC1(3, x3) ACC1(4, x4)
#undef ACC1
        if (g == 0) out[c.x] = o0.x / zS.x;
        else if (g == 1) out[c.y] = o0.y / zS.x;
        else out[c.z] = o0.z / zS.x;
    }
}

// ---- old attn_res_norm: one 768-thread group ----
kernel void attn_res_norm_old(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                          device const ushort *w [[buffer(2)]], device float *out [[buffer(3)]],
                          constant ResArgs &a [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    uint3 c = tid + uint3(0, 768, 1536);
    float3 q0 = float3(Q[c.x], Q[c.y], Q[c.z]) / 48.0f;
    threadgroup float4 part[24][6];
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
    threadgroup float rS[5];
    threadgroup float2 eS[5];
    if (tid < a.nsrc) {
        float4 sum = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 24; i++) sum += part[i][tid];
        float r = 1.0f / sqrt(sum.x / H + EPS);
        rS[tid] = r;
        eS[tid] = float2(sum.y, 0.0f) * r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float2 pS[5];
    threadgroup float zS;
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
    threadgroup float uS[H];
    uS[c.x] = o0.x / zS;
    uS[c.y] = o0.y / zS;
    uS[c.z] = o0.z / zS;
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

// ---- new attn_res_norm: 3 groups, full attn_res + norm reduction repeated
// identically in each group; group g writes only the k=3g..3g+2 norm bands.
kernel void attn_res_norm_new3(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                          device const ushort *w [[buffer(2)]], device float *out [[buffer(3)]],
                          constant ResArgs &a [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    uint3 c = tid + uint3(0, 768, 1536);
    float3 q0 = float3(Q[c.x], Q[c.y], Q[c.z]) / 48.0f;
    threadgroup float4 part[24][6];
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
    threadgroup float rS[5];
    threadgroup float2 eS[5];
    if (tid < a.nsrc) {
        float4 sum = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 24; i++) sum += part[i][tid];
        float r = 1.0f / sqrt(sum.x / H + EPS);
        rS[tid] = r;
        eS[tid] = float2(sum.y, 0.0f) * r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float2 pS[5];
    threadgroup float zS;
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
    threadgroup float uS[H];
    uS[c.x] = o0.x / zS;
    uS[c.y] = o0.y / zS;
    uS[c.z] = o0.z / zS;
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
        if (g == 0) {
            out[tid] = bf(uv[0] * rst * wv[0]);
            out[tid + 256] = bf(uv[1] * rst * wv[1]);
            out[tid + 512] = bf(uv[2] * rst * wv[2]);
        } else if (g == 1) {
            out[tid + 768] = bf(uv[3] * rst * wv[3]);
            out[tid + 1024] = bf(uv[4] * rst * wv[4]);
            out[tid + 1280] = bf(uv[5] * rst * wv[5]);
        } else {
            out[tid + 1536] = bf(uv[6] * rst * wv[6]);
            out[tid + 1792] = bf(uv[7] * rst * wv[7]);
            out[tid + 2048] = bf(uv[8] * rst * wv[8]);
        }
    }
}

// Empty stage for the floor probe: one dispatch with almost no work.
kernel void empty_stage(device uint *out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0xffffffffu) out[0] = gid;
}
