// L6, L18 [S]. Short-step attention projections. Same chain order as
// gemm_step, with lossless lane fragments built and checked by pack_lanes.
#include "common.h"

struct LaneArgs { uint cols, packedRows, stride, tokens; };
struct LaneRow { uint target, base; };
struct Values { ushort2 w[4]; };
struct Codes { ushort2 a, b, c; };

inline ushort2 decode(ushort2 bits, ushort2 offset) {
    return rotate(bits & 0xfff, ushort2(15)) + offset;
}

// The transposed weight fragment contains two adjacent output rows.
// Each lane loads those rows at K and K + 8 for each half of the tile.
inline Values weights(device const ushort *data, uint index, uint prefix,
                      ushort2 low, ushort2 high) {
    if (index >= prefix) {
        device const ushort *raw = data + prefix * 6;
        return reinterpret_cast<device const Values *>(raw)[index - prefix];
    }
    Codes codes = reinterpret_cast<device const Codes *>(data)[index];
    ushort2 last = (codes.a >> 12) | ((codes.b >> 8) & 0xf0) | ((codes.c >> 4) & 0xf00);
    return {{decode(codes.a, low), decode(codes.b, high),
             decode(codes.c, low), decode(last, high)}};
}

kernel void lane_step(device const ushort *data [[buffer(0)]], device const float *x [[buffer(1)]],
                    device float *out [[buffer(2)]], constant LaneArgs &a [[buffer(3)]],
                    device const LaneRow *rows [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                    uint p [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * 16 + lane % 2 * 2 + lane / 8 % 2 * 4;
    ushort2 low = ushort2(rows[row].base, rows[row + 1].base);
    ushort2 high = ushort2(rows[row + 8].base, rows[row + 9].base);
    uint prefix = a.packedRows * (a.cols / 8);
    simdgroup_float8x8 partial[2] = {simdgroup_float8x8(0), simdgroup_float8x8(0)};
    for (uint k = p * 16; k < a.cols; k += 256) {
        uint index = (group * (a.cols / 16) + k / 16) * 32 + lane;
        Values v = weights(data, index, prefix, low, high);
        UNROLL for (uint halfK = 0; halfK < 2; halfK++) {
            simdgroup_float8x8 u;
            simdgroup_load(u, x + k + halfK * 8, a.stride);
            UNROLL for (uint i = 0; i < 2; i++) {
                simdgroup_bfloat8x8 w;
                reinterpret_cast<thread ushort2 &>(w) = v.w[2 * halfK + i];
                simdgroup_multiply_accumulate(partial[i], u, w, partial[i]);
            }
        }
    }
    threadgroup float2 sums[16][2][32];
    UNROLL for (uint i = 0; i < 2; i++) sums[p][i][lane] = mine(partial[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t = lane % 8 / 2 + lane / 16 * 4;
    if (p >= 2 || t >= a.tokens) return;
    float2 result = 0;
    UNROLL for (uint k = 0; k < 16; k++) result += sums[k][p][lane];
    uint dst = row + p * 8;
    out[t * a.stride + rows[dst].target] = bf(result.x);
    out[t * a.stride + rows[dst + 1].target] = bf(result.y);
}
