// Diagnostic variants of the main 32-row rowpair kernel for expert time breakdown.
// MODE 0: NVFP4 e2m1 decode replaced by cheap value; loads (code+scale+fp8) and MMA kept.
// MODE 1: MMA replaced by lane add; loads and decode kept. Diagnostic only, not exact.
#include "common.h"
inline float2 diag_e2m1_pair(uint pair) {
    uint bits = ((pair & 0x00070007u) << 9) | ((pair & 0x00080008u) << 12);
    return float2(as_type<half2>(bits)) * 0x1p14f;
}
struct TileArgs { uint cols, perSlot, stride; };
struct Tile { uint expert, count, item[16]; };
template <uint USERS, bool NVFP4, int MODE>
kernel void diag_rowpair(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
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
                    if (MODE == 0) {
                        float sc = fp8[s[i * 8 * rowScales + c / 16]] * outer;
                        mine(v) = float2(float(code & 15u), float((code >> 4) & 15u)) * sc;
                    } else {
                        mine(v) = diag_e2m1_pair(code | code << 12) * (fp8[s[i * 8 * rowScales + c / 16]] * outer);
                    }
                } else {
                    device const uchar *code = w + i * 8 * rowBytes + c;
                    mine(v) = float2(fp8[code[0]], fp8[code[1]]) * as_type<float>(uint(s[i * 8 * rowScales + c / 32]) << 23);
                }
                if (MODE == 1) {
                    UNROLL for (uint j = 0; j < USERS / 8; j++) mine(part[i][j]) = mine(part[i][j]) + mine(v) + mine(u[j]);
                } else {
                    UNROLL for (uint j = 0; j < USERS / 8; j++) simdgroup_multiply_accumulate(part[i][j], v, u[j], part[i][j]);
                }
            }
        }
        UNROLL for (uint i = 0; i < 4; i++) UNROLL for (uint j = 0; j < USERS / 8; j++) sums[p][i][j][lane] = mine(part[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p >= 4 * (USERS/8)) return;
    uint i = p/(USERS/8), j = p%(USERS/8);
    UNROLL for (uint a = 0; a < 8; ++a) mine(total[i][j]) += sums[a][i][j][lane];
    UNROLL for (uint n = 0; n < 2; n++) {
        uint user = j * 8 + k + n, item = tile.item[user];
        if (user < tile.count) y[item / 8 * a.stride + item % 8 * H + first + i * 8] = bf(mine(total[i][j])[n]);
    }
}
#define DIAG(NAME, USERS, NVFP4, MODE) template [[host_name(NAME)]] kernel void diag_rowpair<USERS, NVFP4, MODE>( \
    device const uchar *, device const uchar *, device const float *, device const float *, \
    device const Tile *, device const float *, device float *, constant TileArgs &, \
    device const float *, uint2, uint, uint);
DIAG("diag_unpack_rowpair_nvfp4_16", 16, true, 0)
DIAG("diag_unpack_rowpair_nvfp4_8", 8, true, 0)
DIAG("diag_arith_rowpair_nvfp4_16", 16, true, 1)
DIAG("diag_arith_rowpair_nvfp4_8", 8, true, 1)
DIAG("diag_arith_rowpair_mxfp8_16", 16, false, 1)
DIAG("diag_arith_rowpair_mxfp8_8", 8, false, 1)

// Diagnostic NVFP4 thin (4/2-user) kernel with only e2m1 decode substituted; code and scale loads kept.
template <uint USERS>
inline void diag_thin_rows(device const uint *codes, device const uchar *scales,
                           device const float *amax, device const float *denom,
                           device const Tile &tile, device const float *x, device float *y,
                           constant TileArgs &a, device const float *fp8, uint group,
                           uint tid, threadgroup float (*part)[THIN_ROWS * 8]) {
    const uint R = THIN_ROWS / 4;
    uint lane = tid % 8, mineR = tid / 8 * R, words = a.cols / 8;
    float outer = amax[tile.expert] / denom[0];
    device const uint *w[R];
    device const uchar *s[R];
    UNROLL for (uint r = 0; r < R; r++) {
        ulong row = ulong(tile.expert) * H + group * THIN_ROWS + mineR + r;
        w[r] = codes + row * words;
        s[r] = scales + row * (words / 2);
    }
    device const float4 *in[USERS];
    float sum[R][USERS];
    UNROLL for (uint t = 0; t < USERS; t++) {
        uint item = tile.item[t];
        in[t] = (device const float4 *)(x + item / 8 * a.stride + (a.perSlot ? item % 8 * a.cols : 0));
        UNROLL for (uint r = 0; r < R; r++) sum[r][t] = 0;
    }
    _Pragma("clang loop unroll_count(USERS <= 2 ? 4 : 1)")
    for (uint i = lane; i < words; i += 8) {
        float4 lo[USERS], hi[USERS];
        UNROLL for (uint t = 0; t < USERS; t++) { lo[t] = in[t][i * 2]; hi[t] = in[t][i * 2 + 1]; }
        UNROLL for (uint r = 0; r < R; r++) {
            uint c = w[r][i];
            float scale = fp8[s[r][i / 2]] * outer;
            float4 first = float4(float(c & 15u), float((c >> 4) & 15u), float((c >> 8) & 15u), float((c >> 12) & 15u)) * scale;
            float4 second = float4(float((c >> 16) & 15u), float((c >> 20) & 15u), float((c >> 24) & 15u), float((c >> 28) & 15u)) * scale;
            UNROLL for (uint t = 0; t < USERS; t++) sum[r][t] = chain(chain(sum[r][t], lo[t], first), hi[t], second);
        }
    }
    UNROLL for (uint r = 0; r < R; r++) UNROLL for (uint t = 0; t < USERS; t++) part[t][(mineR + r) * 8 + lane] = sum[r][t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < THIN_ROWS * USERS; i += 32) {
        uint row = i / USERS, t = i % USERS, item = tile.item[t];
        if (t >= tile.count) continue;
        float total = 0;
        for (uint c = 0; c < 8; c++) total += part[t][row * 8 + c];
        y[item / 8 * a.stride + item % 8 * H + group * THIN_ROWS + row] = bf(total);
    }
}
template <uint USERS>
kernel void diag_unpack_expert_nvfp4(device const uint *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                                     device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                                     device const Tile *tiles [[buffer(4)]], device const float *x [[buffer(5)]],
                                     device float *y [[buffer(6)]], constant TileArgs &a [[buffer(7)]],
                                     device const float *fp8 [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_simdgroup]]) {
    device const Tile &tile = tiles[group.y];
    threadgroup float part[USERS][THIN_ROWS * 8];
    if (tile.count == USERS) diag_thin_rows<USERS>(codes, scales, amax, denom, tile, x, y, a, fp8, group.x, tid, part);
    else diag_thin_rows<USERS - 1>(codes, scales, amax, denom, tile, x, y, a, fp8, group.x, tid, part);
}
template [[host_name("diag_unpack_expert_nvfp4_4")]] kernel void diag_unpack_expert_nvfp4<4>(
    device const uint *, device const uchar *, device const float *, device const float *, device const Tile *,
    device const float *, device float *, constant TileArgs &, device const float *, uint2, uint);
template [[host_name("diag_unpack_expert_nvfp4_2")]] kernel void diag_unpack_expert_nvfp4<2>(
    device const uint *, device const uchar *, device const float *, device const float *, device const Tile *,
    device const float *, device float *, constant TileArgs &, device const float *, uint2, uint);
