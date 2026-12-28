#include "common.h"

// Rows in one threadgroup always share an expert and a slot.
// E2M1_DECODE

// EXPERT_SIGNATURE
    uint lane = tid % 8, pair = tid / 8;
    uint first = group * 8 + pair * 2;
    uint slot = first/H, e = ids[slot], words = a.cols/8;
    ulong base = ulong(e)*H + first%H;
    float outer = amax[e]/denom[0], sum[2] = {0,0};
    device const float4 *in = x + (a.perSlot ? slot * (a.cols / 4) : 0);
    #pragma clang loop unroll_count(UNROLL_FACTOR)
    for (uint i=lane; i<words; i+=8) {
        float4 lo=in[i*2], hi=in[i*2+1];
        UNROLL for (uint r=0;r<2;r++) {
            ulong row=base+r;
            uint c=codes[row*words+i];
            float scale=fp8[scales[row*(words/2)+i/2]]*outer;
            float2 v0=e2m1_pair(c), v1=e2m1_pair(c >> 4);
            float2 v2=e2m1_pair(c >> 8), v3=e2m1_pair(c >> 12);
            sum[r]=chain(sum[r],lo,float4(v0.x,v1.x,v2.x,v3.x)*scale);
            sum[r]=chain(sum[r],hi,float4(v0.y,v1.y,v2.y,v3.y)*scale);
        }
    }
    threadgroup float parts[64];
    parts[pair*16+lane] = sum[0];
    parts[pair*16+8+lane] = sum[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        float total=0;
        for (uint i=0;i<8;i++) total+=parts[tid*8+i];
        y[group*8+tid] = bf(total);
    }
}
