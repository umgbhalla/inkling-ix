// Fixed stride variant of IxSpec.BlockCode, width four. Each pair shares
// a single byte of deltas. Descriptors above 255 index full raw blocks.
inline ushort2 fixed_pair(device const uint *data, device const ushort2 *exceptions,
                          uint count, uint block, uint lane) {
    uint top = data[block];
    ushort2 fallback = exceptions[(top >> 8) * 32 + lane];

    device const uchar *p = (device const uchar *)(data + count) + block * 96;
    uint2 sm = uint2(((device const uchar2 *)p)[lane]);
    uint packed = p[64 + lane];
    uint2 delta = uint2(packed & 15, packed >> 4);
    ushort2 normal = ushort2(((sm & 128) << 8) | ((top - delta) << 7) | (sm & 127));
    return top < 256 ? normal : fallback;
}

kernel void unpack_fixed(device const uint *data [[buffer(0)]],
                         device const ushort2 *exceptions [[buffer(1)]],
                         device ushort2 *out [[buffer(2)]],
                         constant uint &count [[buffer(3)]],
                         uint block [[threadgroup_position_in_grid]],
                         uint lane [[thread_position_in_threadgroup]]) {
    out[block * 32 + lane] = fixed_pair(data, exceptions, count, block, lane);
}

// Refmath O2. Restore exceptional blocks before multiplying in their original lanes.
kernel void gemv_fixed(device const uint *data [[buffer(0)]],
                       device const ushort2 *exceptions [[buffer(1)]],
                       device const ushort2 *x [[buffer(2)]],
                       device float *y [[buffer(3)]],
                       constant uint &nb [[buffer(4)]],
                       constant uint &count [[buffer(5)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_position_in_threadgroup]]) {
    float2 acc = 0.0f;
    #pragma clang loop unroll_count(12)
    for (uint b = 0; b < nb; b++) {
        ushort2 bits = fixed_pair(data, exceptions, count, row * nb + b, lane);
        ushort2 input = x[b * 32 + lane];
        acc += as_type<float2>(uint2(bits) << 16) * as_type<float2>(uint2(input) << 16);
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
// Same pair mapping, reduction and unrolling as gemv_fixed, reading raw words.
kernel void gemv_raw_pair(device const ushort2 *raw [[buffer(0)]],
                          device const ushort2 *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant uint &cols [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]]) {
    float2 acc = 0.0f;
    uint nb = cols / 64;
    #pragma clang loop unroll_count(12)
    for (uint b = 0; b < nb; b++) {
        ushort2 bits = raw[(row * nb + b) * 32 + lane];
        ushort2 input = x[b * 32 + lane];
        acc += as_type<float2>(uint2(bits) << 16) * as_type<float2>(uint2(input) << 16);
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
