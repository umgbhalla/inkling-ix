#include <metal_stdlib>
using namespace metal;

kernel void k(device uint *out [[buffer(0)]], device atomic_ulong *u [[buffer(1)]]) {
    atomic_max_explicit(u, 1ul, memory_order_relaxed);
    atomic_min_explicit(u, 2ul, memory_order_relaxed);
    out[0] = 0u;
}
