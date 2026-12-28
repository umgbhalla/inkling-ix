#include "common.h"

// Q1-Q3, Q6 [S]. Keep the integer code dot exact, then accumulate scaled
// block results in fixed FP32 chains. This differs from the old FP32 dot.
struct Job { uint expert, count, item[16]; };
struct Params { uint cols, perSlot, stride; };
struct Input { half4 a,b,c,d; };
inline half4 doubled(ushort4 code) {
    // The positive doubled magnitudes are 0,1,2,3,4,6,8,12. Direct bits
    // avoid a half subnormal at code 1 (the original value 0.5).
    ushort4 mag = code & 7;
    ushort4 bits = select(ushort4(0),ushort4(0x3c00),mag==1);
    bits = select(bits,ushort4(0x3c00)+(mag<<9),mag>=2);
    return as_type<half4>(bits | ((code & 8)<<12));
}
inline Input unpack(uint2 codes) {
    ushort4 x = as_type<ushort4>(codes);
    return {doubled(x),doubled(x>>4),doubled(x>>8),doubled(x>>12)};
}
inline float exact_dot(Input x, Input w) {
    // Four products per dot, then a pair of sums of eight integers.
    // Each half subtotal is bounded by 1152. The final add must widen.
    half lo = dot(x.a,w.a) + dot(x.b,w.b);
    half hi = dot(x.c,w.c) + dot(x.d,w.d);
    return float(lo) + float(hi);
}
kernel void check_codes(device const uint2 *w [[buffer(0)]], device float *result [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    Input x = unpack(w[i]);
    result[i] = exact_dot(x,x);
}

template <uint USERS, uint R>
kernel void block_expert(device const uint2 *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                         device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                         device const Job *jobs [[buffer(4)]], device const Input *x [[buffer(5)]],
                         device float *y [[buffer(6)]], constant Params &a [[buffer(7)]],
                         device const float *fp8 [[buffer(8)]], device const float *xscale [[buffer(9)]],
                         device const float *xmax [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_simdgroup]]) {
    device const Job &job = jobs[group.y];
    uint lane = tid%8, local = tid/8*R, blocks = a.cols/16;
    uint row = job.expert*H + group.x*(4*R) + local;
    uint offsets[USERS];
    float sums[USERS][R];
    UNROLL for (uint t=0;t<USERS;t++) {
        uint item = job.item[t];
        offsets[t] = item/8*(a.stride/16) + (a.perSlot ? item%8*blocks : 0);
        UNROLL for (uint r=0;r<R;r++) sums[t][r] = 0;
    }
    _Pragma("clang loop unroll_count(USERS <= 2 ? 3 : 1)")
    for (uint b=lane;b<blocks;b+=8) {
        Input w[R];
        float ws[R];
        UNROLL for (uint r=0;r<R;r++) {
            uint idx = (row+r)*blocks+b;
            w[r] = unpack(codes[idx]);
            ws[r] = fp8[scales[idx]];
        }
        UNROLL for (uint t=0;t<USERS;t++) {
            Input xv = x[offsets[t]+b];
            float sx = xscale[offsets[t]+b];
            UNROLL for (uint r=0;r<R;r++) sums[t][r] = fma(exact_dot(xv,w[r]), sx*ws[r], sums[t][r]);
        }
    }
    threadgroup float part[USERS][4*R*8];
    UNROLL for (uint t=0;t<USERS;t++)
        UNROLL for (uint r=0;r<R;r++) part[t][(local+r)*8+lane]=sums[t][r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint z=tid; z<4*R*USERS; z+=32) {
        uint r=z/USERS, t=z%USERS, item=job.item[t];
        float total=0;
        UNROLL for (uint c=0;c<8;c++) total+=part[t][r*8+c];
        float outer=xmax[a.perSlot ? item : item/8]*amax[job.expert];
        y[item/8*a.stride+item%8*H+group.x*(4*R)+r] = bf((total*0.25f)*outer*(1.0f/(1536.0f*denom[0])));
    }
}
