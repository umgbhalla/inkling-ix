// Same raw byte decoder and matrix lane mapping as rowpair.metal.
// One output tile per group. Preserve all eight FP32 chains and fold in order.
#include "common.h"

struct Tile { uint expert, count, item[16]; };
struct TileArgs { uint cols, perSlot, stride; };

inline float2 unpack_pair(uint byte) {
    uint word = byte | (byte << 12);
    uint bits = ((word & 0x00070007u) << 9) | ((word & 0x00080008u) << 12);
    return float2(as_type<half2>(bits)) * 0x1p14f;
}

// R and U count blocks of eight rows and eight tokens. With two chains
// per SIMD group, both belong to the same scaled block of sixteen columns.
template<uint R, uint U, uint CHAINS>
inline void multiply(device const uchar *codes, device const uchar *scales, float outer,
                     device const Tile *tile, device const float *x, device float *y,
                     constant TileArgs &a, device const float *fp8, uint gx, uint lane,
                     uint sg, threadgroup float2 *sums) {
    uint r = lane % 8 / 2 + lane / 16 * 4, k = lane % 2 * 2 + lane / 8 % 2 * 4;
    uint first = gx * R * 8 + r;
    ulong row = ulong(tile->expert) * H + first;
    uint bytes = a.cols / 2, blocks = a.cols / 16;
    device const uchar *w = codes + row * bytes + k/2;
    device const uchar *s = scales + row * blocks;
    device const float *in[U][2];
    simdgroup_float8x8 acc[CHAINS][R][U];
    UNROLL for (uint j=0; j<U; j++) UNROLL for (uint t=0; t<2; t++) {
        uint item = tile[j/2].item[(j%2)*8+k+t];
        in[j][t] = x + item/8*a.stride + (a.perSlot ? item%8*a.cols : 0) + r;
    }
    UNROLL for (uint d=0; d<CHAINS; d++)
        UNROLL for (uint i=0; i<R; i++) UNROLL for (uint j=0; j<U; j++)
            acc[d][i][j] = simdgroup_float8x8(0);
    for (uint b = sg*CHAINS*8; b < a.cols; b += 64) {
        simdgroup_float8x8 inputs[CHAINS][U];
        UNROLL for (uint d=0; d<CHAINS; d++) UNROLL for (uint j=0; j<U; j++)
            mine(inputs[d][j]) = float2(in[j][0][b+d*8], in[j][1][b+d*8]);
        UNROLL for (uint i=0; i<R; i++) {
            float scale = fp8[s[i*8*blocks + b/16]] * outer;
            UNROLL for (uint d=0; d<CHAINS; d++) {
                simdgroup_float8x8 v;
                mine(v) = unpack_pair(w[i*8*bytes + b/2 + d*4]) * scale;
                UNROLL for (uint j=0; j<U; j++)
                    simdgroup_multiply_accumulate(acc[d][i][j], v, inputs[d][j], acc[d][i][j]);
            }
        }
    }
    UNROLL for (uint d=0; d<CHAINS; d++) UNROLL for (uint i=0; i<R; i++) UNROLL for (uint j=0; j<U; j++)
        sums[((sg*CHAINS+d)*R*U + i*U + j)*32 + lane] = mine(acc[d][i][j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m=sg; m<R*U; m+=8/CHAINS) {
        uint i = m/U, j = m%U;
        float2 total = 0;
        UNROLL for (uint p=0; p<8; p++) total += sums[(p*R*U + m)*32 + lane];
        UNROLL for (uint h=0; h<2; h++) {
            uint user = j*8+k+h;
            if (user < tile->count) {
                uint item = tile[user/16].item[user%16];
                y[item/8*a.stride + item%8*H + first+i*8] = bf(total[h]);
            }
        }
    }
}

template<uint R, uint U, uint CHAINS>
kernel void wide(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                 device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                 device const Tile *tiles [[buffer(4)]], device const float *x [[buffer(5)]],
                 device float *y [[buffer(6)]], constant TileArgs &a [[buffer(7)]],
                 device const float *fp8 [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 sums[8*R*U*32];
    device const Tile *tile = tiles + group.y;
    if (U == 4 && tile->count == 0) return;
    float outer = amax[tile->expert] / denom[0];
    if (U == 4 && tile->count <= 16) {
        multiply<4,2,1>(codes, scales, outer, tile, x, y, a, fp8, group.x, lane, sg, sums);
    } else {
        multiply<R,U,CHAINS>(codes, scales, outer, tile, x, y, a, fp8, group.x, lane, sg, sums);
    }
}

#define WIDE(NAME, R, U, CHAINS) template [[host_name(NAME)]] kernel void wide<R,U,CHAINS>( \
    device const uchar *, device const uchar *, device const float *, device const float *, \
    device const Tile *, device const float *, device float *, constant TileArgs &, \
    device const float *, uint2, uint, uint);
WIDE("wide_rows", 8, 2, 1)
WIDE("wide_users", 4, 4, 1)
WIDE("wide_scale", 4, 2, 2)
