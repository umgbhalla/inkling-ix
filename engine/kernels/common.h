#pragma once
#include <metal_stdlib>
using namespace metal;

// Activations are f32 buffers that hold bf16-rounded values. Tags (L15) etc. are equations in spec/refmath.md.
constant uint H = 2304;
constant float EPS = 1e-6f;
// Conv inputs kept per stream, by position. A conv reads 3 back. The rest lets a draft step of up to 29 tokens be
// rejected without losing anything (KVLayout.past).
constant uint PAST = 32;
constant uint BLOCK_ROWS = 4096;  // global attention adds up its positions in blocks of this many, then the blocks in order
constant uint THIN_ROWS = 8;  // rows of one threadgroup of expert_thin; both planners size its grid with this
constant uint RING = 1024 + 512;  // cache rows of a local visit: the window plus one prompt chunk (KVLayout.ring)

inline float widen(ushort b) { return as_type<float>(uint(b) << 16); }
inline float4 widen(ushort4 b) { return as_type<float4>(uint4(b) << 16); }
inline ushort bf_bits(float x) {  // nearest-even to bf16
    uint u = as_type<uint>(x);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf(float x) { return widen(bf_bits(x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// The low nibbles of two 16-bit words give halves scaled by 2^-14 [S].
// Moving the compensating 2^14 to the rounded scale changes only its exponent
// for the model's range, so the final product rounds to the same bits.
inline float2 e2m1_raw(uint pair) {
    uint bits = ((pair & 0x00070007u) << 9) | ((pair & 0x00080008u) << 12);
    return float2(as_type<half2>(bits));
}
inline float nvfp4_scale(float block, float outer) { return (block * outer) * 0x1p14f; }

// Every a * b + c in these kernels that chunk and one-token paths share is written fma(a, b, c). A plain a * b + c lets
// the last compiler stage round once or twice as it likes, and nothing would make it choose alike in two kernels.
// Four-tap short conv, oldest input first. The first product is fused, as the compiler did before this was pinned.
inline float conv4(float4 w, float x3, float x2, float x1, float now) {
    return fma(w.w, now, fma(w.z, x1, fma(w.x, x3, w.y * x2)));
}
// Output projection conv epilogue, shared by single-token wo and short-check wo+conv.
inline void finish_wo_channel(float now, float lag3, float lag2, float lag1,
                              device const ushort4 *taps, device float *hist, device float *y,
                              uint pos, uint c, uint stride, uint token) {
    float dot = conv4(widen(taps[c]), lag3, lag2, lag1, now);
    y[token * stride + c] = bf((dot + now) / sqrt(5.0f));
    hist[(pos % PAST) * H + c] = now;
}
#define UNROLL _Pragma("clang loop unroll(full)")

// Sum order of every weight matrix product (measured and explained in probes/chunk-mm):
//   part[p] = chain of fused multiply-adds over the column blocks p, p + P, p + 2P, ..., columns ascending, from 0
//   output  = ((0 + part[0]) + part[1]) + ... + part[P - 1]
// Dense matrices: P = 16, blocks of 16 columns. Experts: P = 8, blocks of 8 (NVFP4) or 16 (MXFP8). One-token kernels give each chain its own lane. Chunk kernels run the
// chains one after another with simdgroup_multiply_accumulate, which adds in the same order. So both give the same bits.
inline float chain(float s, float4 x, float4 w) {
    s = fma(x.x, w.x, s);
    s = fma(x.y, w.y, s);
    s = fma(x.z, w.z, s);
    return fma(x.w, w.w, s);
}
// One dense chain. w and x start at the chain's first block.
inline float dense_chain(device const ushort4 *w, device const float4 *x, uint cols) {
    float s = 0;
    for (uint b = 0; b < cols / 4; b += 64)
        UNROLL for (uint i = 0; i < 4; i++) s = chain(s, x[b + i], widen(w[b + i]));
    return s;
}
// The two elements of an 8x8 matrix that this lane holds.
inline thread float2 &mine(thread simdgroup_float8x8 &m) { return reinterpret_cast<thread float2 &>(m); }
