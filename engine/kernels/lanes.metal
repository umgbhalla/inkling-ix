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

struct LaneConvArgs { uint cols, packedRows, stride, tokens, pos; };

// Shared by lane_step and lane_step_wo_conv. All threads reach the barrier.
inline float2 lane_step_project(device const ushort *data, device const float *x,
                                device const LaneRow *rows, uint cols, uint packedRows,
                                uint stride, uint group, uint p, uint lane,
                                threadgroup float2 *sums) {
    uint row = group * 16 + lane % 2 * 2 + lane / 8 % 2 * 4;
    ushort2 low = ushort2(rows[row].base, rows[row + 1].base);
    ushort2 high = ushort2(rows[row + 8].base, rows[row + 9].base);
    uint prefix = packedRows * (cols / 8);
    simdgroup_float8x8 partial[2] = {simdgroup_float8x8(0), simdgroup_float8x8(0)};
    for (uint k = p * 16; k < cols; k += 256) {
        uint index = (group * (cols / 16) + k / 16) * 32 + lane;
        Values v = weights(data, index, prefix, low, high);
        UNROLL for (uint halfK = 0; halfK < 2; halfK++) {
            simdgroup_float8x8 u;
            simdgroup_load(u, x + k + halfK * 8, stride);
            UNROLL for (uint i = 0; i < 2; i++) {
                simdgroup_bfloat8x8 w;
                reinterpret_cast<thread ushort2 &>(w) = v.w[2 * halfK + i];
                simdgroup_multiply_accumulate(partial[i], u, w, partial[i]);
            }
        }
    }
    UNROLL for (uint i = 0; i < 2; i++) sums[(p * 2 + i) * 32 + lane] = mine(partial[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 result = 0;
    if (p < 2) {
        UNROLL for (uint k = 0; k < 16; k++) result += sums[(k * 2 + p) * 32 + lane];
    }
    return result;
}

kernel void lane_step(device const ushort *data [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *out [[buffer(2)]], constant LaneArgs &a [[buffer(3)]],
                      device const LaneRow *rows [[buffer(4)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint p [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 sums[16][2][32];
    float2 result = lane_step_project(data, x, rows, a.cols, a.packedRows, a.stride, group, p, lane, &sums[0][0][0]);
    uint row = group * 16 + lane % 2 * 2 + lane / 8 % 2 * 4;
    uint t = lane % 8 / 2 + lane / 16 * 4;
    if (p >= 2 || t >= a.tokens) return;
    uint dst = row + p * 8;
    out[t * a.stride + rows[dst].target] = bf(result.x);
    out[t * a.stride + rows[dst + 1].target] = bf(result.y);
}

// Output projection for a 2..8-token check plus its static short conv and history write.
kernel void lane_step_wo_conv(device const ushort *data [[buffer(0)]], device const float *x [[buffer(1)]],
                              device float *out [[buffer(2)]], constant LaneConvArgs &a [[buffer(3)]],
                              device const LaneRow *rows [[buffer(4)]], device float *hist [[buffer(5)]],
                              device const ushort4 *taps [[buffer(6)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint p [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 sums[16][2][32];
    threadgroup float woS[8][16];
    float2 result = lane_step_project(data, x, rows, a.cols, a.packedRows, a.stride, group, p, lane, &sums[0][0][0]);
    uint t = lane % 8 / 2 + lane / 16 * 4;
    if (p < 2 && t < a.tokens) {
        result = float2(bf(result.x), bf(result.y));
        uint local = lane % 2 * 2 + lane / 8 % 2 * 4 + p * 8;
        woS[t][local] = result.x;
        woS[t][local + 1] = result.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint flat = p * 32 + lane;
    if (flat < a.tokens * 16) {
        uint tt = flat / 16, q = flat % 16;
        uint c = rows[group * 16 + q].target;
        float now = woS[tt][q];
        float lag1 = 1 <= tt ? woS[tt - 1][q] : hist[((a.pos + tt - 1) % PAST) * H + c];
        float lag2 = 2 <= tt ? woS[tt - 2][q] : hist[((a.pos + tt - 2) % PAST) * H + c];
        float lag3 = 3 <= tt ? woS[tt - 3][q] : hist[((a.pos + tt - 3) % PAST) * H + c];
        finish_wo_channel(now, lag3, lag2, lag1, taps, hist, out, a.pos + tt, c, a.stride, tt);
    }
}
