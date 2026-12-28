#include "common.h"
inline float2 e2m1_pair(uint pair) {
    uint bits = ((pair & 0x00070007u) << 9) | ((pair & 0x00080008u) << 12);
    return float2(as_type<half2>(bits)) * 0x1p14f;
}

struct TileArgs { uint cols, perSlot, stride; };
struct Tile { uint expert, count, item[16]; };
// (L23-L26) Share every expert input across two sets of rows.
// Keep the original eight partial sums and fold them in increasing order.
template <uint USERS, bool NVFP4>
kernel void rowpair(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                        device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                        device const Tile *tiles [[buffer(4)]], device const float *x [[buffer(5)]],
                        device float *y [[buffer(6)]], constant TileArgs &a [[buffer(7)]],
                        device const float *fp8 [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]], uint p [[simdgroup_index_in_threadgroup]]) {
    device const Tile &tile = tiles[group.y];
    // Adjacent NVFP4 chains share a scale for 16 columns. For a full
    // tile each SIMD group keeps two independent sums for those chains.
    const uint CHAINS = NVFP4 && USERS == 16 ? 2 : 1;
    const uint U = USERS / 8, BLOCK = NVFP4 ? 8 : 16;
    uint r = lane % 8 / 2 + lane / 16 * 4, k = lane % 2 * 2 + lane / 8 % 2 * 4;
    uint first = group.x * 32 + r, rowBytes = NVFP4 ? a.cols / 2 : a.cols, rowScales = a.cols / (NVFP4 ? 16 : 32);
    ulong row = ulong(tile.expert) * H + first;
    float outer = NVFP4 ? amax[tile.expert] / denom[0] : 1;
    device const uchar *w = codes + row * rowBytes + (NVFP4 ? k / 2 : k), *s = scales + row * rowScales;
    // The input matrix has columns as rows: this lane holds column c + r of users k and k + 1.
    device const float *in[U][2];
    UNROLL for (uint j = 0; j < U; j++) {
        UNROLL for (uint i = 0; i < 2; i++) {
            uint item = tile.item[j * 8 + k + i];
            in[j][i] = x + item / 8 * a.stride + (a.perSlot ? item % 8 * a.cols : 0) + r;
        }
    }
    threadgroup float2 sums[8][4][U][32];
    simdgroup_float8x8 part[CHAINS][4][U];
    UNROLL for (uint d = 0; d < CHAINS; d++) UNROLL for (uint i = 0; i < 4; i++)
        UNROLL for (uint j = 0; j < U; j++) part[d][i][j] = simdgroup_float8x8(0);
    for (uint b = p * CHAINS * BLOCK; b < a.cols; b += 8 * BLOCK) {
        UNROLL for (uint c = b; c < b + BLOCK; c += 8) {
            simdgroup_float8x8 u[CHAINS][U];
            UNROLL for (uint d = 0; d < CHAINS; d++) UNROLL for (uint j = 0; j < U; j++)
                mine(u[d][j]) = float2(in[j][0][c + d * 8], in[j][1][c + d * 8]);
            UNROLL for (uint i = 0; i < 4; i++) {
                uchar scaleCode = s[i * 8 * rowScales + c / (2 * BLOCK)];
                float scale = NVFP4 ? fp8[scaleCode] * outer : as_type<float>(uint(scaleCode) << 23);
                UNROLL for (uint d = 0; d < CHAINS; d++) {
                    simdgroup_float8x8 v;
                    if (NVFP4) {
                        uint code = w[i * 8 * rowBytes + c / 2 + d * 4];
                        mine(v) = e2m1_pair(code | code << 12) * scale;
                    } else {
                        device const uchar *code = w + i * 8 * rowBytes + c;
                        mine(v) = float2(fp8[code[0]], fp8[code[1]]) * scale;
                    }
                    UNROLL for (uint j = 0; j < U; j++)
                        simdgroup_multiply_accumulate(part[d][i][j], v, u[d][j], part[d][i][j]);
                }
            }
        }
    }
    UNROLL for (uint d = 0; d < CHAINS; d++) UNROLL for (uint i = 0; i < 4; i++)
        UNROLL for (uint j = 0; j < U; j++) sums[p * CHAINS + d][i][j][lane] = mine(part[d][i][j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each SIMD group finishes one or two tiles in the original chain order.
    for (uint m = p; m < 4 * U; m += 8 / CHAINS) {
        uint i = m / U, j = m % U;
        float2 total = 0;
        UNROLL for (uint chain = 0; chain < 8; chain++) total += sums[chain][i][j][lane];
        UNROLL for (uint n = 0; n < 2; n++) {
            uint user = j * 8 + k + n, item = tile.item[user];
            if (user < tile.count) y[item / 8 * a.stride + item % 8 * H + first + i * 8] = bf(total[n]);
        }
    }
}

template [[host_name("rowpair_nvfp4_16_scale")]] kernel void rowpair<16, true>(
    device const uchar *, device const uchar *, device const float *, device const float *,
    device const Tile *, device const float *, device float *, constant TileArgs &,
    device const float *, uint2, uint, uint);

template [[host_name("rowpair_mxfp8_16")]] kernel void rowpair<16, false>(
    device const uchar *, device const uchar *, device const float *, device const float *,
    device const Tile *, device const float *, device float *, constant TileArgs &,
    device const float *, uint2, uint, uint);

template [[host_name("rowpair_nvfp4_8")]] kernel void rowpair<8, true>(
    device const uchar *, device const uchar *, device const float *, device const float *,
    device const Tile *, device const float *, device float *, constant TileArgs &,
    device const float *, uint2, uint, uint);

template [[host_name("rowpair_mxfp8_8")]] kernel void rowpair<8, false>(
    device const uchar *, device const uchar *, device const float *, device const float *,
    device const Tile *, device const float *, device float *, constant TileArgs &,
    device const float *, uint2, uint, uint);
