// Same raw and naive baselines. Preserve their lane order and final serial sum.
#include "../../metal-undoc/blockcode_gemv.metal"

// Each thread handles two adjacent words in independent scalar chains.
// Read a 32-bit window ending at the last halfword of the pair of deltas.
// Its first halfword can be in the raw region, even at width zero.
inline ushort2 decode_window(device const uchar *payload, uint desc, uint lane) {
    uint w = (desc >> 8) & 15;
    device const ushort *p = (device const ushort *)(payload + (desc >> 12) * 8);
    uint end = (lane + 1) * (2 * w);
    uint words = (end + 15) >> 4;
    uint pair = uint(p[30 + words]) | (uint(p[31 + words]) << 16);
    uint shift = 32 + end - (words << 4) - 2 * w;
    uint offsets = pair >> (shift & 31);
    uint2 delta = uint2(offsets, offsets >> w) & ((1u << w) - 1);
    uint2 sm = uint2(as_type<uchar2>(p[lane]));
    return ushort2(((sm & 128) << 8) | (((desc & 255) - delta) << 7) | (sm & 127));
}

kernel void unpack_window(device const uchar *data [[buffer(0)]],
                          device const ulong *bases [[buffer(1)]],
                          device ushort *out [[buffer(2)]],
                          constant uint &count [[buffer(3)]],
                          uint block [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]]) {
    uint group = block >> 16;
    uint length = min(65536u, count - (group << 16));
    device const uchar *start = data + bases[group];
    uint desc = ((device const uint *)start)[block & 65535];
    ((device ushort2 *)out)[block * 32 + lane] = decode_window(start + length * 4, desc, lane);
}

// Refmath O2. Resolve the group once per contiguous span of a row.
// A row crossing the boundary resumes the same accumulator in the next group.
kernel void gemv_window(device const uchar *data [[buffer(0)]],
                        device const ulong *bases [[buffer(1)]],
                        device const ushort *x [[buffer(2)]],
                        device float *y [[buffer(3)]],
                        constant uint &nb [[buffer(4)]],
                        constant uint &count [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_position_in_threadgroup]]) {
    float2 acc = 0.0f;
    uint b = 0;
    while (b < nb) {
        uint first = row * nb + b;
        uint group = first >> 16;
        uint local = first & 65535;
        uint length = min(65536u, count - (group << 16));
        device const uchar *start = data + bases[group];
        device const uint *desc = (device const uint *)start + local;
        device const uchar *payload = start + length * 4;
        uint n = min(nb - b, length - local);
        #pragma clang loop unroll_count(12)
        for (uint i = 0; i < n; i++) {
            ushort2 bits = decode_window(payload, desc[i], lane);
            ushort2 input = ((device const ushort2 *)x)[(b + i) * 32 + lane];
            acc += as_type<float2>(uint2(bits) << 16) * as_type<float2>(uint2(input) << 16);
        }
        b += n;
    }
    threadgroup float2 partial[32];
    partial[lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float sum = 0.0f;
        for (uint i = 0; i < 32; i++) {
            sum += partial[i].x;
            sum += partial[i].y;
        }
        y[row] = sum;
    }
}

#include "fixed.metal"
