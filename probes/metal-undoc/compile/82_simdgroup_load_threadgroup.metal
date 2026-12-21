#include <metal_stdlib>
using namespace metal;

kernel void k(device half *out [[buffer(0)]], device half *in [[buffer(1)]]) {
    threadgroup half tile[64];
    tile[0] = in[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<half, 8, 8> a;
    simdgroup_load(a, tile, 8, ulong2(0, 0), false);
    simdgroup_store(a, out, 8, ulong2(0, 0), false);
}
