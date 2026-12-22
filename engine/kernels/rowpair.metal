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
    const uint BLOCK = NVFP4 ? 8 : 16;
    uint r = lane % 8 / 2 + lane / 16 * 4, k = lane % 2 * 2 + lane / 8 % 2 * 4;
    uint first = group.x * 32 + r, rowBytes = NVFP4 ? a.cols / 2 : a.cols, rowScales = a.cols / (NVFP4 ? 16 : 32);
    ulong row = ulong(tile.expert) * H + first;
    float outer = NVFP4 ? amax[tile.expert] / denom[0] : 1;
    device const uchar *w = codes + row * rowBytes + (NVFP4 ? k / 2 : k), *s = scales + row * rowScales;
    // The input matrix has columns as rows: this lane holds column c + r of users k and k + 1.
    device const float *in[USERS / 8][2];
    simdgroup_float8x8 total[4][USERS / 8];
    UNROLL for (uint j = 0; j < USERS / 8; j++) {
        UNROLL for (uint i = 0; i < 2; i++) {
            uint item = tile.item[j * 8 + k + i];
            in[j][i] = x + item / 8 * a.stride + (a.perSlot ? item % 8 * a.cols : 0) + r;
            total[i][j] = simdgroup_float8x8(0);
            total[i + 2][j] = simdgroup_float8x8(0);
        }
    }
    threadgroup float2 sums[8][4][USERS/8][32];
    {
        simdgroup_float8x8 part[4][USERS / 8];
        UNROLL for (uint i = 0; i < 4; i++) UNROLL for (uint j = 0; j < USERS / 8; j++) part[i][j] = simdgroup_float8x8(0);
        for (uint b = p * BLOCK; b < a.cols; b += 8 * BLOCK) UNROLL for (uint c = b; c < b + BLOCK; c += 8) {
            simdgroup_float8x8 u[USERS / 8], v;
            UNROLL for (uint j = 0; j < USERS / 8; j++) mine(u[j]) = float2(in[j][0][c], in[j][1][c]);
            UNROLL for (uint i = 0; i < 4; i++) {
                if (NVFP4) {
                    uint code = w[i * 8 * rowBytes + c / 2];
                    mine(v) = e2m1_pair(code | code << 12) * (fp8[s[i * 8 * rowScales + c / 16]] * outer);
                } else {
                    device const uchar *code = w + i * 8 * rowBytes + c;
                    mine(v) = float2(fp8[code[0]], fp8[code[1]]) * as_type<float>(uint(s[i * 8 * rowScales + c / 32]) << 23);
                }
                UNROLL for (uint j = 0; j < USERS / 8; j++) simdgroup_multiply_accumulate(part[i][j], v, u[j], part[i][j]);
            }
        }
        UNROLL for (uint i = 0; i < 4; i++) UNROLL for (uint j = 0; j < USERS / 8; j++) sums[p][i][j][lane] = mine(part[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p >= 4 * (USERS/8)) return;
    uint i = p/(USERS/8), j = p%(USERS/8);
    UNROLL for (uint a=0; a<8; ++a) mine(total[i][j]) += sums[a][i][j][lane];
    UNROLL for (uint n = 0; n < 2; n++) {
        uint user = j * 8 + k + n, item = tile.item[user];
        if (user < tile.count) y[item / 8 * a.stride + item % 8 * H + first + i * 8] = bf(mine(total[i][j])[n]);
    }
}

template [[host_name("rowpair_nvfp4_16")]] kernel void rowpair<16, true>(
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
