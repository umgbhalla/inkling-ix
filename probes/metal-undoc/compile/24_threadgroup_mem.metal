#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]], constant float *in [[buffer(1)]],
              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smem[256];
    smem[tid] = in[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = smem[(tid + 1) & 255];
    threadgroup_barrier(mem_flags::mem_none);
    out[tid] = v;
}
