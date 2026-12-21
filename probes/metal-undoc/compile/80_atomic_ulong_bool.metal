#include <metal_stdlib>
using namespace metal;

kernel void k(device atomic_ulong *u [[buffer(0)]], device atomic_bool *b [[buffer(1)]],
              device uint *out [[buffer(2)]]) {
    ulong old = atomic_fetch_add_explicit(u, 1ul, memory_order_relaxed);
    atomic_store_explicit(b, true, memory_order_relaxed);
    bool v = atomic_load_explicit(b, memory_order_relaxed);
    out[0] = uint(old) + uint(v);
}
