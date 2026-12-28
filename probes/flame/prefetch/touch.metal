#include "common.h"

// Only the actual route can update the prediction for the next pass.
kernel void retain_route(device const uint *ids [[buffer(0)]],
                         device uint *saved [[buffer(1)]],
                         uint tid [[thread_position_in_grid]]) {
    saved[tid] = ids[tid];
}

// One word in each 64-byte interval. All predicted weights are read-only.
// The checksum prevents elimination of the loads and has no model consumers.
kernel void touch_w13(device const uchar *codes [[buffer(0)]],
                      device const uint *ids [[buffer(1)]],
                      device uint *sums [[buffer(2)]],
                      constant uint2 &a [[buffer(3)]],
                      uint tid [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint slot = tid / a.y, index = tid % a.y;
    uint off = ids[slot] * a.x + index * 64;
    uint sum = simd_sum(*(device const uint *)(codes + off));
    if (lane == 0) sums[tid / 32] = sum;
}
