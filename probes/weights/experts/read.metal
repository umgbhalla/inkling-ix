#include <metal_stdlib>
using namespace metal;

// Read the same cold code and scale planes, retaining one checksum per page.
kernel void read_weights(device const uint4 *codes [[buffer(0)]],
                         device const uint4 *scales [[buffer(1)]],
                         device uint *out [[buffer(2)]],
                         constant uint &codePages [[buffer(3)]],
                         uint page [[threadgroup_position_in_grid]],
                         uint lane [[thread_position_in_threadgroup]]) {
    device const uint4 *p = page < codePages ? codes + page * 256
                                              : scales + (page - codePages) * 256;
    uint4 val = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 256; i += 32) val += p[i + lane];
    uint sum = simd_sum(val.x + val.y + val.z + val.w);
    if (!lane) out[page] = sum;
}
