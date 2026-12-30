// Is the cheap division equal to x / c in every bit? Constants: every float. Shared divisors: random pairs.
#include <metal_stdlib>
using namespace metal;
#include "divide.h"
struct Args { uint base; float c; };
kernel void constant_all(device atomic_uint *out [[buffer(0)]], constant Args &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint bits = a.base + i;
    float x = as_type<float>(bits);
    if (!isfinite(x)) return;
    volatile float c = a.c;
    uint want = as_type<uint>(x / c), got = as_type<uint>(divide(x, a.c, 1.0f / c));
    if (want != got) {
        atomic_fetch_add_explicit(&out[0], 1, memory_order_relaxed);
        uint e = (bits >> 23) & 255;
        atomic_fetch_min_explicit(&out[1], e, memory_order_relaxed);
        atomic_fetch_max_explicit(&out[2], e, memory_order_relaxed);
    }
}
inline uint mix(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
kernel void shared_random(device atomic_uint *out [[buffer(0)]], constant Args &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint h = mix(a.base + i), g = mix(h ^ 0x9e3779b9u);
    // x with exponents 2^-40 .. 2^40, z from 2^-20 to 2^20, all mantissas and both signs of x
    float x = as_type<float>((h & 0x807fffffu) | ((87 + (g >> 24) % 81) << 23));
    float z = as_type<float>((g & 0x007fffffu) | ((107 + (h >> 23 & 255) % 41) << 23));
    float r = 1.0f / z;
    uint want = as_type<uint>(x / z), got = as_type<uint>(divide(x, z, r));
    if (want != got) atomic_fetch_add_explicit(&out[0], 1, memory_order_relaxed);
    if (want != as_type<uint>(x * r)) atomic_fetch_add_explicit(&out[3], 1, memory_order_relaxed);
}
// 1 / b for every float from 1 up
kernel void reciprocal_all(device atomic_uint *out [[buffer(0)]], constant Args &a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float b = as_type<float>(a.base + i);
    if (!isfinite(b)) return;
    if (as_type<uint>(1.0f / b) != as_type<uint>(reciprocal(b))) {
        atomic_fetch_add_explicit(&out[0], 1, memory_order_relaxed);
        uint e = ((a.base + i) >> 23) & 255;
        atomic_fetch_min_explicit(&out[1], e, memory_order_relaxed);
        atomic_fetch_max_explicit(&out[2], e, memory_order_relaxed);
    }
}
