#include "common.h"

// L15-L17 [S]. One block only. The host keeps long global inputs on the
// original kernel. Even shared-score variants mirror all device writes.
struct Args { uint pos, stride, cap, window; };
template <uint Heads, bool Shared>
kernel void short_check(device const float4 *q [[buffer(0)]],
                        device const ushort4 *K [[buffer(1)]],
                        device const ushort4 *V [[buffer(2)]],
                        device const float *bias [[buffer(3)]],
                        device const float *sink [[buffer(4)]],
                        device const float4 *gate [[buffer(5)]],
                        device float *score [[buffer(6)]],
                        device float4 *out [[buffer(7)]],
                        constant Args &a [[buffer(8)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint t = group / (24 / Heads), h = group % (24 / Heads) * Heads;
    uint off = t * a.stride, pos = a.pos + t;
    bool dyn = a.window == 0;
    uint first = !dyn && pos + 1 > a.window ? pos + 1 - a.window : 0;
    threadgroup float local[Heads][Shared ? 1536 : 1];
    threadgroup float tops[Heads][8], sums[Heads][8];
    threadgroup float4 accs[Heads][8][32];
    float4 query[Heads], acc[Heads];
    float top[Heads], z[Heads];
    UNROLL for (uint m=0;m<Heads;m++) {
        query[m] = q[off/4 + (h+m)*32 + lane];
        top[m] = -INFINITY;
        z[m] = 0;
        acc[m] = 0;
    }
    uint row = dyn ? first+sg : (first+sg)%RING;
    #pragma clang loop unroll_count(6)
    for (uint j=first+sg;j<=pos;j+=8) {
        float4 k = widen(K[(row*8+h/3)*32+lane]);
        uint dist = pos-j;
        UNROLL for (uint m=0;m<Heads;m++) {
            float s = simd_sum(dot(query[m], k)) / sqrt(128.0f);
            if (dist<1024) s += bias[off+(h+m)*1024+dist];
            if (lane==0) {
                score[off+(h+m)*a.cap+j-first] = s;
                if (Shared) local[m][j-first] = s;
            }
            top[m] = max(top[m],s);
        }
        row += 8;
        if (!dyn && row>=RING) row-=RING;
    }
    if (lane==0) UNROLL for (uint m=0;m<Heads;m++) tops[m][sg] = top[m];
    if (Shared) threadgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    UNROLL for (uint m=0;m<Heads;m++) {
        top[m] = -INFINITY;
        for (uint i=0;i<8;i++) top[m]=max(top[m],tops[m][i]);
    }
    row = dyn ? first+sg : (first+sg)%RING;
    #pragma clang loop unroll_count(6)
    for (uint j=first+sg;j<=pos;j+=8) {
        float4 v = widen(V[(row*8+h/3)*32+lane]);
        UNROLL for (uint m=0;m<Heads;m++) {
            float s = Shared ? local[m][j-first] : score[off+(h+m)*a.cap+j-first];
            float e = exp(s-top[m]);
            z[m] += e;
            acc[m] = fma(float4(e),v,acc[m]);
        }
        row += 8;
        if (!dyn && row>=RING) row-=RING;
    }
    UNROLL for (uint m=0;m<Heads;m++) {
        if (lane==0) sums[m][sg] = z[m];
        accs[m][sg][lane] = acc[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    UNROLL for (uint m=0;m<Heads;m++) {
        float total=0;
        float4 value=0;
        for (uint i=0;i<8;i++) { total+=sums[m][i]; value+=accs[m][i][lane]; }
        float f = exp(top[m]-top[m]);
        float zs = fma(total,f,0.0f);
        float4 values = fma(value,float4(f),float4(0));
        float open = sigmoid(top[m]+log(zs)-sink[off+h+m]);
        uint idx = off/4+(h+m)*32+lane;
        float4 g=gate[idx], o=values/zs*open;
        out[idx] = float4(bf(o.x*sigmoid(g.x)),bf(o.y*sigmoid(g.y)),
                          bf(o.z*sigmoid(g.z)),bf(o.w*sigmoid(g.w)));
    }
}

template [[host_name("shared_one")]] kernel void short_check<1,true>(
    device const float4 *, device const ushort4 *, device const ushort4 *, device const float *,
    device const float *, device const float4 *, device float *, device float4 *, constant Args &,uint,uint,uint);
template [[host_name("shared_three")]] kernel void short_check<3,true>(
    device const float4 *, device const ushort4 *, device const ushort4 *, device const float *,
    device const float *, device const float4 *, device float *, device float4 *, constant Args &,uint,uint,uint);
template [[host_name("device_three")]] kernel void short_check<3,false>(
    device const float4 *, device const ushort4 *, device const ushort4 *, device const float *,
    device const float *, device const float4 *, device float *, device float4 *, constant Args &,uint,uint,uint);
