#include <metal_stdlib>
using namespace metal;

kernel void k(device atomic<float> *acc [[buffer(0)]], device float *out [[buffer(1)]]) {
    atomic_fetch_add_explicit(acc, 1.0f, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_release, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup, thread_scope_threadgroup);
    simdgroup_barrier(mem_flags::mem_threadgroup, thread_scope_simdgroup);
    out[0] = atomic_load_explicit(acc, memory_order_relaxed);
}
