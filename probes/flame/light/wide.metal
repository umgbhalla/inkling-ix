#include "common.h"
struct ResArgs { uint nsrc, nq; int add; uint src[6]; };

// Each source is scored in exactly the original SIMD and lane order.
kernel void early_score(device const float *R [[buffer(0)]], device const float *Q [[buffer(1)]],
                        device float4 *stats [[buffer(2)]], constant ResArgs &a [[buffer(3)]],
                        uint n [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    uint3 c = tid + uint3(0,768,1536);
    device const float *s = R + a.src[n]*H;
    float3 x = float3(s[c.x],s[c.y],s[c.z]);
    float3 q0 = float3(Q[c.x], Q[c.y], Q[c.z])/48.0f, q1=0, q2=0;
    if (a.nq == 3) {
        q1 = float3(Q[H+c.x], Q[H+c.y], Q[H+c.z])/48.0f;
        q2 = float3(Q[2*H+c.x], Q[2*H+c.y], Q[2*H+c.z])/48.0f;
    }
    threadgroup float4 partial[24];
    float4 p = simd_sum(float4(dot(x,x),dot(x,q0),dot(x,q1),dot(x,q2)));
    if (simd_is_first()) partial[sg]=p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid==0) {
        float4 total=0;
        UNROLL for (uint i=0;i<24;i++) total+=partial[i];
        float r=1.0f/sqrt(total.x/H+EPS);
        stats[n] = float4(r,total.yzw*r);
    }
}

kernel void wide_copy(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) { dst[i]=src[i]; }

kernel void wide_mx(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    constant uint &stride [[buffer(2)]], uint2 tid [[thread_position_in_grid]]) {
    uint i=tid.y*stride+tid.x;
    // MX_SIMD
}
