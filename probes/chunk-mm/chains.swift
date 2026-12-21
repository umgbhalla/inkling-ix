// One sum order for decode and prompt chunks: P interleaved chains of fused multiply-adds.
//   part[p] = chain over the 8-column blocks b = p, p + P, p + 2P, ..., columns in ascending order
//   output  = ((0 + part[0]) + part[1]) + ... + part[P - 1]
// Experts: P = 8, blocks of 8 columns. Dense: P = 32, and gemv2 / gemm2 use blocks of 2 columns. Compares speed with the engine's kernels and bits between the two new forms.
// Run: probes/harness/ixprobe NAME --lease gpu -- ./chains PATH/ix.metallib
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let H = 2304
let source = """
#include <metal_stdlib>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
constant uint H = 2304;
inline float bf(float x) { uint u = as_type<uint>(x); return as_type<float>(((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) << 16); }
inline float2 e2m1_pair(uint pair) {
    uint bits = ((pair & 0x00070007u) << 9) | ((pair & 0x00080008u) << 12);
    return float2(as_type<half2>(bits)) * 0x1p14f;
}
inline thread float2 &mine(thread simdgroup_float8x8 &m) { return reinterpret_cast<thread float2 &>(m); }

kernel void gemv8(device const ushort4 *W [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                  constant uint2 &a [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const ushort4 *w = W + ulong(row) * (a.x / 4) + lane * 2;
    device const float4 *u = x + lane * 2;
    float s = 0;
    for (uint b = 0; b < a.x / 256; b++) {
        float4 v = as_type<float4>(uint4(w[b * 64]) << 16), t = as_type<float4>(uint4(w[b * 64 + 1]) << 16);
        float4 p = u[b * 64], q = u[b * 64 + 1];
        s = fma(p.x, v.x, s); s = fma(p.y, v.y, s); s = fma(p.z, v.z, s); s = fma(p.w, v.w, s);
        s = fma(q.x, t.x, s); s = fma(q.y, t.y, s); s = fma(q.z, t.z, s); s = fma(q.w, t.w, s);
    }
    threadgroup float part[32];
    part[lane] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { s = 0; for (uint i = 0; i < 32; i++) s += part[i]; y[row] = s; }
}

template <uint R, uint T>
kernel void gemm8(device const bfloat *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                  constant uint4 &a [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]]) {  // cols, rows
    simdgroup_float8x8 total[T / 8][R / 8];
    UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++) total[k][i] = simdgroup_float8x8(0);
    device const bfloat *w = W + ulong(g.x) * R * a.x;
    device const float *in = x + g.y * T * a.x;
    for (uint p = 0; p < 32; p++) {
        simdgroup_float8x8 acc[T / 8][R / 8];
        UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++) acc[k][i] = simdgroup_float8x8(0);
        for (uint c = p * 8; c < a.x; c += 256) {
            simdgroup_float8x8 u[T / 8];
            simdgroup_bfloat8x8 v[R / 8];
            UNROLL for (uint k = 0; k < T / 8; k++) simdgroup_load(u[k], in + k * 8 * a.x + c, a.x);
            UNROLL for (uint i = 0; i < R / 8; i++) simdgroup_load(v[i], w + i * 8 * a.x + c, a.x, ulong2(0), true);
            UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++)
                simdgroup_multiply_accumulate(acc[k][i], u[k], v[i], acc[k][i]);
        }
        UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++) mine(total[k][i]) += mine(acc[k][i]);
    }
    UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++)
        simdgroup_store(total[k][i], y + (g.y * T + k * 8) * a.y + g.x * R + i * 8, a.y);
}
template [[host_name("gemm8_16x16")]] kernel void gemm8<16, 16>(device const bfloat *, device const float *, device float *, constant uint4 &, uint2);
template [[host_name("gemm8_32x16")]] kernel void gemm8<32, 16>(device const bfloat *, device const float *, device float *, constant uint4 &, uint2);
template [[host_name("gemm8_16x8")]] kernel void gemm8<16, 8>(device const bfloat *, device const float *, device float *, constant uint4 &, uint2);

// The same with blocks of 2 columns. Lanes read memory exactly as the engine's gemv does.
kernel void gemv2(device const ushort2 *W [[buffer(0)]], device const float2 *x [[buffer(1)]], device float *y [[buffer(2)]],
                  constant uint2 &a [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint nb = a.x / 64;
    device const ushort2 *w = W + ulong(row) * nb * 32 + lane;
    device const float2 *u = x + lane;
    float s = 0;
    _Pragma("clang loop unroll_count(12)")
    for (uint b = 0; b < nb; b++) {
        float2 v = as_type<float2>(uint2(w[b * 32]) << 16), p = u[b * 32];
        s = fma(p.x, v.x, s); s = fma(p.y, v.y, s);
    }
    threadgroup float part[32];
    part[lane] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { s = 0; for (uint i = 0; i < 32; i++) s += part[i]; y[row] = s; }
}
// chains = 32 keeps gemv2's bits. chains = 1 is the plain left-to-right chain, a speed control.
template <uint R, uint T, uint P>
kernel void gemm2(device const ushort2 *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                  constant uint4 &a [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint r = lane % 8 / 2 + lane / 16 * 4, k = lane % 2 * 2 + lane / 8 % 2 * 4;  // element (r, k) and (r, k + 1)
    simdgroup_float8x8 total[R / 8][T / 8];
    UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++) total[i][j] = simdgroup_float8x8(0);
    device const ushort2 *w = W + (ulong(g.x) * R + r) * (a.x / 2) + k / 2 * (P == 1 ? 1 : 32);
    // Column of matrix row r: pairs are 64 columns apart.
    device const float *u0 = x + (g.y * T + k) * a.x + r % 2 + r / 2 * (P == 1 ? 2 : 64);
    for (uint p = 0; p < P; p++) {
        simdgroup_float8x8 acc[R / 8][T / 8];
        UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++) acc[i][j] = simdgroup_float8x8(0);
        for (uint c = p; c < a.x / 2; c += P == 1 ? 4 : 128) {
            simdgroup_float8x8 u[T / 8], v;
            UNROLL for (uint j = 0; j < T / 8; j++) mine(u[j]) = float2(u0[j * 8 * a.x + c * 2], u0[(j * 8 + 1) * a.x + c * 2]);
            UNROLL for (uint i = 0; i < R / 8; i++) {
                mine(v) = as_type<float2>(uint2(w[i * 8 * (a.x / 2) + c]) << 16);
                UNROLL for (uint j = 0; j < T / 8; j++) simdgroup_multiply_accumulate(acc[i][j], v, u[j], acc[i][j]);
            }
        }
        UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++) mine(total[i][j]) += mine(acc[i][j]);
    }
    UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++) UNROLL for (uint e = 0; e < 2; e++)
        y[(g.y * T + j * 8 + k + e) * a.y + g.x * R + i * 8 + r] = mine(total[i][j])[e];
}
#define GEMM2(R, T, P) template [[host_name("gemm2_" #R "x" #T "_" #P)]] kernel void gemm2<R, T, P>(device const ushort2 *, device const float *, device float *, constant uint4 &, uint2, uint);
GEMM2(16, 16, 1) GEMM2(16, 8, 32) GEMM2(8, 16, 32) GEMM2(16, 16, 32) GEMM2(32, 16, 32)

// Contiguous chains: part[p] covers columns p * L ... p * L + L - 1, with L = cols / P.
kernel void gemvS(device const ushort4 *W [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                  constant uint2 &a [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint n = a.x / 128;  // groups of 4 columns per lane
    device const ushort4 *w = W + ulong(row) * (a.x / 4) + lane * n;
    device const float4 *u = x + lane * n;
    float s = 0;
    for (uint b = 0; b < n; b++) {
        float4 v = as_type<float4>(uint4(w[b]) << 16), p = u[b];
        s = fma(p.x, v.x, s); s = fma(p.y, v.y, s); s = fma(p.z, v.z, s); s = fma(p.w, v.w, s);
    }
    threadgroup float part[32];
    part[lane] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { s = 0; for (uint i = 0; i < 32; i++) s += part[i]; y[row] = s; }
}
template <uint R, uint T>
kernel void gemmS(device const bfloat *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                  constant uint4 &a [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 total[T / 8][R / 8];
    UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++) total[k][i] = simdgroup_float8x8(0);
    device const bfloat *w = W + ulong(g.x) * R * a.x;
    device const float *in = x + g.y * T * a.x;
    for (uint c = 0; c < a.x;) {
        simdgroup_float8x8 acc[T / 8][R / 8];
        UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++) acc[k][i] = simdgroup_float8x8(0);
        for (uint end = c + a.x / 32; c < end; c += 8) {
            simdgroup_float8x8 u[T / 8];
            simdgroup_bfloat8x8 v[R / 8];
            UNROLL for (uint k = 0; k < T / 8; k++) simdgroup_load(u[k], in + k * 8 * a.x + c, a.x);
            UNROLL for (uint i = 0; i < R / 8; i++) simdgroup_load(v[i], w + i * 8 * a.x + c, a.x, ulong2(0), true);
            UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++)
                simdgroup_multiply_accumulate(acc[k][i], u[k], v[i], acc[k][i]);
        }
        UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++) mine(total[k][i]) += mine(acc[k][i]);
    }
    UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++)
        simdgroup_store(total[k][i], y + (g.y * T + k * 8) * a.y + g.x * R + i * 8, a.y);
}
#define GEMMS(R, T) template [[host_name("gemmS_" #R "x" #T)]] kernel void gemmS<R, T>(device const bfloat *, device const float *, device float *, constant uint4 &, uint2);
GEMMS(16, 16) GEMMS(32, 16) GEMMS(16, 32)

kernel void expertS(device const uint *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                    device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                    device const uint *ids [[buffer(4)]], device const float4 *x [[buffer(5)]], device float *y [[buffer(6)]],
                    constant uint2 &a [[buffer(7)]], device const float *fp8 [[buffer(8)]],
                    uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    uint r = group * 4 + tid / 8, lane = tid % 8, slot = r / H, e = ids[slot], words = a.x / 8, n = words / 8;
    ulong row = ulong(e) * H + r % H;
    float outer = amax[e] / denom[0], s = 0;
    device const uint *w = codes + row * words;
    device const uchar *sc = scales + row * (words / 2);
    device const float4 *u = x + (a.y ? slot * a.x / 4 : 0);
    for (uint i = lane * n; i < lane * n + n; i++) {
        uint c = w[i];
        float k = fp8[sc[i / 2]] * outer;
        float2 v0 = e2m1_pair(c), v1 = e2m1_pair(c >> 4), v2 = e2m1_pair(c >> 8), v3 = e2m1_pair(c >> 12);
        float4 lo = float4(v0.x, v1.x, v2.x, v3.x) * k, hi = float4(v0.y, v1.y, v2.y, v3.y) * k, p = u[i * 2], q = u[i * 2 + 1];
        s = fma(p.x, lo.x, s); s = fma(p.y, lo.y, s); s = fma(p.z, lo.z, s); s = fma(p.w, lo.w, s);
        s = fma(q.x, hi.x, s); s = fma(q.y, hi.y, s); s = fma(q.z, hi.z, s); s = fma(q.w, hi.w, s);
    }
    threadgroup float part[32];
    part[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { s = 0; for (uint i = 0; i < 8; i++) s += part[tid + i]; y[r] = bf(s); }
}

// Blocks of 16 columns, as in the NVFP4 format: one scale per step.
kernel void expert16(device const uint2 *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                     device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                     device const uint *ids [[buffer(4)]], device const float4 *x [[buffer(5)]], device float *y [[buffer(6)]],
                     constant uint2 &a [[buffer(7)]], device const float *fp8 [[buffer(8)]],
                     uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    uint r = group * 4 + tid / 8, lane = tid % 8, slot = r / H, e = ids[slot], nb = a.x / 16;
    ulong row = ulong(e) * H + r % H;
    float outer = amax[e] / denom[0], s = 0;
    device const uint2 *w = codes + row * nb;
    device const uchar *sc = scales + row * nb;
    device const float4 *u = x + (a.y ? slot * a.x / 4 : 0);
    for (uint b = lane; b < nb; b += 8) {
        uint2 word = w[b];
        float k = fp8[sc[b]] * outer;
        UNROLL for (uint h = 0; h < 2; h++) {
            uint c = word[h];
            float2 v0 = e2m1_pair(c), v1 = e2m1_pair(c >> 4), v2 = e2m1_pair(c >> 8), v3 = e2m1_pair(c >> 12);
            float4 lo = float4(v0.x, v1.x, v2.x, v3.x) * k, hi = float4(v0.y, v1.y, v2.y, v3.y) * k;
            float4 p = u[b * 4 + h * 2], q = u[b * 4 + h * 2 + 1];
            s = fma(p.x, lo.x, s); s = fma(p.y, lo.y, s); s = fma(p.z, lo.z, s); s = fma(p.w, lo.w, s);
            s = fma(q.x, hi.x, s); s = fma(q.y, hi.y, s); s = fma(q.z, hi.z, s); s = fma(q.w, hi.w, s);
        }
    }
    threadgroup float part[32];
    part[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { s = 0; for (uint i = 0; i < 8; i++) s += part[tid + i]; y[r] = bf(s); }
}
// Dense with 16 chains of 16-column blocks: 2 rows per group.
kernel void gemv16(device const ushort4 *W [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                   constant uint2 &a [[buffer(3)]], uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
    uint lane = tid % 16, row = group * 2 + tid / 16;
    if (row >= a.y) return;
    device const ushort4 *w = W + ulong(row) * (a.x / 4) + lane * 4;
    device const float4 *u = x + lane * 4;
    float s = 0;
    for (uint b = 0; b < a.x / 4; b += 64)
        UNROLL for (uint i = 0; i < 4; i++) {
            float4 v = as_type<float4>(uint4(w[b + i]) << 16), p = u[b + i];
            s = fma(p.x, v.x, s); s = fma(p.y, v.y, s); s = fma(p.z, v.z, s); s = fma(p.w, v.w, s);
        }
    threadgroup float part[32];
    part[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { s = 0; for (uint i = 0; i < 16; i++) s += part[tid + i]; y[row] = s; }
}
template <uint R, uint T>
kernel void gemm16(device const bfloat *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                   constant uint4 &a [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 total[T / 8][R / 8];
    UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++) total[k][i] = simdgroup_float8x8(0);
    device const bfloat *w = W + ulong(g.x) * R * a.x;
    device const float *in = x + g.y * T * a.x;
    for (uint p = 0; p < 16; p++) {
        simdgroup_float8x8 acc[T / 8][R / 8];
        UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++) acc[k][i] = simdgroup_float8x8(0);
        for (uint b = p * 16; b < a.x; b += 256) UNROLL for (uint c = b; c < b + 16; c += 8) {
            simdgroup_float8x8 u[T / 8];
            simdgroup_bfloat8x8 v[R / 8];
            UNROLL for (uint k = 0; k < T / 8; k++) simdgroup_load(u[k], in + k * 8 * a.x + c, a.x);
            UNROLL for (uint i = 0; i < R / 8; i++) simdgroup_load(v[i], w + i * 8 * a.x + c, a.x, ulong2(0), true);
            UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++)
                simdgroup_multiply_accumulate(acc[k][i], u[k], v[i], acc[k][i]);
        }
        UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++) mine(total[k][i]) += mine(acc[k][i]);
    }
    UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++)
        simdgroup_store(total[k][i], y + (g.y * T + k * 8) * a.y + g.x * R + i * 8, a.y);
}
#define GEMM16(R, T) template [[host_name("gemmL_" #R "x" #T)]] kernel void gemm16<R, T>(device const bfloat *, device const float *, device float *, constant uint4 &, uint2);
GEMM16(16, 16) GEMM16(32, 16)

// One token: 4 rows per group, 8 lanes per row, a word of 8 weights per step.
kernel void expert8(device const uint *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                    device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                    device const uint *ids [[buffer(4)]], device const float4 *x [[buffer(5)]], device float *y [[buffer(6)]],
                    constant uint2 &a [[buffer(7)]], device const float *fp8 [[buffer(8)]],
                    uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    uint r = group * 4 + tid / 8, lane = tid % 8, slot = r / H, e = ids[slot], words = a.x / 8;
    ulong row = ulong(e) * H + r % H;
    float outer = amax[e] / denom[0], s = 0;
    device const uint *w = codes + row * words;
    device const uchar *sc = scales + row * (words / 2);
    device const float4 *u = x + (a.y ? slot * a.x / 4 : 0);
    for (uint i = lane; i < words; i += 8) {
        uint c = w[i];
        float k = fp8[sc[i / 2]] * outer;
        float2 v0 = e2m1_pair(c), v1 = e2m1_pair(c >> 4), v2 = e2m1_pair(c >> 8), v3 = e2m1_pair(c >> 12);
        float4 lo = float4(v0.x, v1.x, v2.x, v3.x) * k, hi = float4(v0.y, v1.y, v2.y, v3.y) * k, p = u[i * 2], q = u[i * 2 + 1];
        s = fma(p.x, lo.x, s); s = fma(p.y, lo.y, s); s = fma(p.z, lo.z, s); s = fma(p.w, lo.w, s);
        s = fma(q.x, hi.x, s); s = fma(q.y, hi.y, s); s = fma(q.z, hi.z, s); s = fma(q.w, hi.w, s);
    }
    threadgroup float part[32];
    part[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { s = 0; for (uint i = 0; i < 8; i++) s += part[tid + i]; y[r] = bf(s); }
}

// Chunk: R rows of one expert by T users. A lane holds elements (r, k) and (r, k + 1) of an 8x8 matrix.
struct Args { uint cols, perSlot, stride; };
template <uint R, uint T> struct Tile { uint expert, count, item[T]; };
template <uint R, uint T, uint B>
kernel void expert_mm(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                      device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                      device const Tile<R, T> *tiles [[buffer(4)]], device const float *x [[buffer(5)]], device float *y [[buffer(6)]],
                      constant Args &a [[buffer(7)]], device const float *fp8 [[buffer(8)]],
                      uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const Tile<R, T> &tile = tiles[g.y];
    uint first = g.x * R, r = lane % 8 / 2 + lane / 16 * 4, k = lane % 2 * 2 + lane / 8 % 2 * 4;
    ulong row = ulong(tile.expert) * H + first + r;
    float outer = amax[tile.expert] / denom[0];
    device const uchar *w = codes + row * (a.cols / 2) + k / 2, *sc = scales + row * (a.cols / 16);
    device const float *in[T];
    UNROLL for (uint t = 0; t < T; t++) in[t] = x + tile.item[t] / 8 * a.stride + (a.perSlot ? tile.item[t] % 8 * a.cols : 0);
    simdgroup_float8x8 total[R / 8][T / 8];
    UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++) total[i][j] = simdgroup_float8x8(0);
    // Lane part of the 8 x 8 user matrix (column c + r, users k and k + 1).
    device const float *ua[T / 8], *ub[T / 8];
    UNROLL for (uint j = 0; j < T / 8; j++) { ua[j] = in[j * 8 + k] + r; ub[j] = in[j * 8 + k + 1] + r; }
    for (uint p = 0; p < 8; p++) {
        simdgroup_float8x8 acc[R / 8][T / 8];
        UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++) acc[i][j] = simdgroup_float8x8(0);
        for (uint b0 = p * B; b0 < a.cols; b0 += 8 * B) UNROLL for (uint c = b0; c < b0 + B; c += 8) {
            simdgroup_float8x8 u[T / 8], v;
            UNROLL for (uint j = 0; j < T / 8; j++) mine(u[j]) = float2(ua[j][c], ub[j][c]);
            UNROLL for (uint i = 0; i < R / 8; i++) {
                uint b = w[i * 8 * (a.cols / 2) + c / 2];
                mine(v) = e2m1_pair(b | b << 12) * (fp8[sc[i * 8 * (a.cols / 16) + c / 16]] * outer);
                UNROLL for (uint j = 0; j < T / 8; j++) simdgroup_multiply_accumulate(acc[i][j], v, u[j], acc[i][j]);
            }
        }
        UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++) mine(total[i][j]) += mine(acc[i][j]);
    }
    UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++) UNROLL for (uint e = 0; e < 2; e++) {
        uint t = j * 8 + k + e;
        if (t < tile.count) y[tile.item[t] / 8 * a.stride + tile.item[t] % 8 * H + first + i * 8 + r] = bf(mine(total[i][j])[e]);
    }
}
#define EXPERT(N, R, T, S) template [[host_name(N #R "x" #T)]] kernel void expert_mm<R, T, S>(device const uchar *, device const uchar *, \\
    device const float *, device const float *, device const Tile<R, T> *, device const float *, device float *, constant Args &, device const float *, uint2, uint);
EXPERT("expert_mm_", 16, 16, 8) EXPERT("expert_mL_", 16, 8, 16) EXPERT("expert_mL_", 32, 8, 16) EXPERT("expert_mL_", 16, 16, 16)
"""
let options = MTLCompileOptions()
options.mathMode = .safe
let lib = try! device.makeLibrary(source: source, options: options)
let engine = try! device.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
let paired = engine.functionNames.contains("gemm_32")
let wide = engine.functionNames.contains("expert_nvfp4_16") ? "expert_nvfp4_16" : "expert_nvfp4_wide"
let engineTile = paired ? (wide, 16, 16, true) : ("expert_nvfp4_tile", 4, 4, true)
guard paired || engine.functionNames.contains("gemm"),
      ["gemv", "expert_nvfp4", engineTile.0].allSatisfy(engine.functionNames.contains) else {
    print("Unknown engine layout. Use the matching engine library.")
    exit(2)
}
func make(_ n: Int) -> MTLBuffer { device.makeBuffer(length: n, options: .storageModeShared)! }
func p<T>(_ b: MTLBuffer, _ t: T.Type) -> UnsafeMutablePointer<T> { b.contents().assumingMemoryBound(to: t) }
var seed: UInt64 = 7
func bits() -> UInt32 { seed = seed &* 6364136223846793005 &+ 1442695040888963407; return UInt32(truncatingIfNeeded: seed >> 32) }
func value(_ mask: UInt32) -> UInt32 { let b = bits(); return (b & 0x80000000) | ((124 + (b >> 23) % 4) << 23) | (b & mask) }

typealias Job = (buffers: [(MTLBuffer, Int)], args: [UInt32], at: Int, grid: MTLSize)
func size(_ w: Int, _ h: Int = 1) -> MTLSize { MTLSize(width: w, height: h, depth: 1) }
func time(_ name: String, _ fromEngine: Bool, _ jobs: [Job], reps: Int = 6) -> Double {
    let pipe = try! device.makeComputePipelineState(function: (fromEngine ? engine : lib).makeFunction(name: name)!)
    var best = Double.infinity, busy = 0.0
    // The GPU clock drops while the CPU prepares data. Keep it busy for 40 ms before trusting a time.
    var rep = 0
    while rep < reps || (reps > 1 && busy < 0.04) {
        rep += 1
        let cb = queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        enc.setComputePipelineState(pipe)
        for job in jobs {
            for (i, b) in job.buffers.enumerated() { enc.setBuffer(b.0, offset: b.1, index: i < job.at ? i : i + 1) }
            job.args.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: job.at) }
            enc.dispatchThreadgroups(job.grid, threadsPerThreadgroup: size(32))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        precondition(cb.error == nil, "\(name) \(String(describing: cb.error))")
        best = min(best, cb.gpuEndTime - cb.gpuStartTime)
        busy += cb.gpuEndTime - cb.gpuStartTime
    }
    return best
}
var failed = false
// Each copy has a private output region. Check every token, excluding stride padding.
func compare(_ expected: Data, _ result: MTLBuffer, copies: Int, tokens: Int, pitch: Int, offset: Int) -> String {
    let bytes = expected.count / tokens
    return expected.withUnsafeBytes { want in
        for c in 0..<copies {
            for t in 0..<tokens {
                let p = result.contents() + ((c * tokens + t) * pitch + offset) * 4
                if memcmp(want.baseAddress! + t * bytes, p, bytes) != 0 {
                    failed = true
                    return "DIFFERENT bits in copy \(c), token \(t) [M]"
                }
            }
        }
        return "same bits"
    }
}

do {  // dense
    let rows = 3072, cols = H, tokens = 128, copies = 24, n = rows * cols
    let bytes = tokens * rows * 4
    let W = make(n * 2 * copies), x = make(tokens * cols * 4), y = make(4 * bytes), y1 = make(rows * copies * 4)
    func groups(_ name: String) -> MTLSize {
        size(name == "gemv16" || (name == "gemv" && paired) ? rows / 2 : rows)
    }
    for i in 0..<n { p(W, UInt16.self)[i] = UInt16(value(0x7f0000) >> 16) }
    for c in 1..<copies { memcpy(W.contents() + c * n * 2, W.contents(), n * 2) }
    for i in 0..<tokens * cols { p(x, UInt32.self)[i] = value(0x7fffff) }
    for round in 0..<2 {
        for (name, production) in round == 0 ? [("gemv", true), ("gemv8", false), ("gemv16", false)] : [("gemv16", false), ("gemv8", false), ("gemv", true)] {
            let s = time(name, production, (0..<copies).map { c in ([(W, c * n * 2), (x, 0), (y1, c * rows * 4)], [UInt32(cols), production ? 0 : UInt32(rows)], 3, groups(name)) }) / Double(copies)
            print(String(format: "dense  one token   %@  %.1f us  %.0f GB/s", name.padding(toLength: 18, withPad: " ", startingAt: 0), s * 1e6, Double(n * 2) / s / 1e9))
        }
    }
    func single(_ name: String, engineKernel: Bool = false) -> Data {
        var out = Data()
        for t in 0..<tokens {
            let args = [UInt32(cols), engineKernel ? 0 : UInt32(rows)]
            _ = time(name, engineKernel, [([(W, 0), (x, t * cols * 4), (y1, 0)], args, 3, groups(name))], reps: 1)
            out += Data(bytes: y1.contents(), count: rows * 4)
        }
        return out
    }
    // Production gemm uses a common pitch in floats for input and output.
    let padded = make(bytes), denseTile = paired ? ("gemm_32", 32, 16) : ("gemm", 4, 4)
    for t in 0..<tokens {
        memcpy(padded.contents() + t * rows * 4, x.contents() + t * cols * 4, cols * 4)
    }
    let baseline = single("gemv", engineKernel: true)
    let ones = ["gemm8": single("gemv8"), "gemmL": single("gemv16")]
    let cases = [denseTile, ("gemm2_16x16_1", 16, 16), ("gemm8_32x16", 32, 16), ("gemmL_16x16", 16, 16),
                 ("gemmL_32x16", 32, 16), ("gemm2_16x16_1", 16, 16), denseTile]
    for (name, r, t) in cases {
        let production = name == denseTile.0
        let args: [UInt32] = production ? [UInt32(cols), 0, UInt32(rows), UInt32(tokens)] : [UInt32(cols), UInt32(rows), 0, 0]
        let jobs: [Job] = (0..<4).map { c in
            ([(W, c * n * 2), (production ? padded : x, 0), (y, c * bytes)], args, 3, size(rows / r, tokens / t))
        }
        let s = time(name, production, jobs) / 4
        var result = "speed control"
        if !name.hasSuffix("_1") {
            let want = production ? baseline : ones[String(name.prefix(5))]!
            result = compare(want, y, copies: 4, tokens: tokens, pitch: rows, offset: 0)
        }
        print(String(format: "dense  128 tokens  %@  %.3f ms  %.2f TFLOPS  ", name.padding(toLength: 18, withPad: " ", startingAt: 0), s * 1e3, 2 * Double(n * tokens) / s / 1e12)
              + result)
    }
}
for cols in [H, H / 2] {  // experts: 32 of them, 64 tokens, 16 users each
    let experts = 32, tokens = 64, perSlot = cols != H, inputs = perSlot ? 8 * cols : cols, stride = inputs + 8 * H
    let codes = make(experts * H * cols / 2), scales = make(experts * H * cols / 16), amax = make(experts * 4), denom = make(4), fp8 = make(1024)
    let work = make(2 * tokens * stride * 4), ids = make(experts * 4), y1 = make(8 * H * 4 * 4)
    for i in 0..<codes.length / 4 { p(codes, UInt32.self)[i] = bits() }
    for i in 0..<scales.length { p(scales, UInt8.self)[i] = UInt8(40 + bits() % 60) }
    for i in 0..<256 { let e = (i >> 3) & 15, m = Float(i & 7), v = e == 0 ? m * 0x1p-9 : (8 + m) * Float(sign: .plus, exponent: e - 10, significand: 1); p(fp8, Float.self)[i] = i & 128 != 0 ? -v : v }
    for i in 0..<experts { p(amax, Float.self)[i] = 0.7 + Float(i) / 50; p(ids, UInt32.self)[i] = UInt32(i) }
    p(denom, Float.self)[0] = 1536
    for t in 0..<tokens { for c in 0..<inputs { p(work, UInt32.self)[t * stride + c] = value(0x7fffff) } }
    // Token t, slot s uses expert (t % 4) * 8 + s.
    for round in 0..<2 {
        for (name, production) in round == 0 ? [("expert_nvfp4", true), ("expert8", false), ("expert16", false)] : [("expert16", false), ("expert8", false), ("expert_nvfp4", true)] {
            let s = time(name, production, (0..<4).map { q in ([(codes, 0), (scales, 0), (amax, 0), (denom, 0), (ids, q * 32), (work, 0), (y1, q * 8 * H * 4), (fp8, 0)], [UInt32(cols), perSlot ? 1 : 0], 7, size(2 * H)) }) / 4
            print(String(format: "expert %d one token   %@  %.1f us  %.0f GB/s", cols, name.padding(toLength: 18, withPad: " ", startingAt: 0), s * 1e6, Double(8 * H * cols) * 0.5625 / s / 1e9))
        }
    }
    func single(_ name: String, engineKernel: Bool = false) -> Data {
        var one = Data()
        for t in 0..<tokens {
            _ = time(name, engineKernel, [([(codes, 0), (scales, 0), (amax, 0), (denom, 0), (ids, t % 4 * 32), (work, t * stride * 4), (y1, 0), (fp8, 0)], [UInt32(cols), perSlot ? 1 : 0], 7, size(2 * H))], reps: 1)
            one += Data(bytes: y1.contents(), count: 8 * H * 4)
        }
        return one
    }
    let ones = ["expert_mm": single("expert8"), "expert_mL": single("expert16")]
    let baseline = single("expert_nvfp4", engineKernel: true)
    for (name, r, users, production) in [engineTile, ("expert_mm_16x16", 16, 16, false), ("expert_mL_16x8", 16, 8, false), ("expert_mL_32x8", 32, 8, false), ("expert_mL_16x16", 16, 16, false), engineTile] {
        var plan: [UInt32] = []
        for e in 0..<experts { for part in 0..<16 / users {
            plan += [UInt32(e), UInt32(users)] + (0..<users).map { UInt32(((part * users + $0) * 4 + e / 8) * 8 + e % 8) }
        } }
        let tiles = make(plan.count * 4)
        memcpy(tiles.contents(), plan, plan.count * 4)
        // The encoder is concurrent. Inputs are shared, each copy writes a separate slab.
        let jobs: [Job] = (0..<2).map { copy in
            let offset = (copy * tokens * stride + inputs) * 4
            for t in 0..<tokens { memset(work.contents() + offset + t * stride * 4, 0, 8 * H * 4) }
            return ([(codes, 0), (scales, 0), (amax, 0), (denom, 0), (tiles, 0), (work, 0), (work, offset), (fp8, 0)],
                    [UInt32(cols), perSlot ? 1 : 0, UInt32(stride)], 7, size(H / r, experts * 16 / users))
        }
        let s = time(name, production, jobs) / 2
        let want = production ? baseline : ones[String(name.prefix(9))]!
        let result = compare(want, work, copies: 2, tokens: tokens, pitch: stride, offset: inputs)
        print(String(format: "expert %d 512 items  %@  %.3f ms  %.2f TFLOPS  ", cols, name.padding(toLength: 18, withPad: " ", startingAt: 0), s * 1e3, 2 * Double(512 * H * cols) / s / 1e12) + result)
    }
}
if failed { exit(1) }
