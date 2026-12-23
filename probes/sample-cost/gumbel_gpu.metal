#include "gumbel.h"
kernel void gumbel_words_kernel(device const uint2 *w [[buffer(0)]],
                                device float *o [[buffer(1)]],
                                uint gid [[thread_position_in_grid]]) {
    uint2 v = w[gid];
    o[gid] = gumbel_from_words(v.x, v.y);
}
kernel void gumbel_hash_kernel(device const uint4 *k [[buffer(0)]],
                               device uint2 *o [[buffer(1)]],
                               uint gid [[thread_position_in_grid]]) {
    uint4 v = k[gid];
    uint64_t z = gumbel_hash64(v.x, v.y, v.z);
    o[gid] = uint2((uint)z, (uint)(z >> 32));
}
kernel void gumbel_noise_kernel(device const uint4 *k [[buffer(0)]],
                                device float *o [[buffer(1)]],
                                uint gid [[thread_position_in_grid]]) {
    uint4 v = k[gid];
    o[gid] = gumbel_noise(v.x, v.y, v.z);
}
