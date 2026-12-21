#pragma once
#include <metal_stdlib>
using namespace metal;

// Activations are f32 buffers that hold bf16-rounded values. Tags (L15) etc. are equations in spec/refmath.md.
constant uint H = 2304;
constant float EPS = 1e-6f;
constant uint RING = 1024 + 128;  // cache rows of a local visit: the window plus one prompt chunk (KVLayout.ring)

inline float widen(ushort b) { return as_type<float>(uint(b) << 16); }
inline float4 widen(ushort4 b) { return as_type<float4>(uint4(b) << 16); }
inline ushort bf_bits(float x) {  // nearest-even to bf16
    uint u = as_type<uint>(x);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf(float x) { return widen(bf_bits(x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
