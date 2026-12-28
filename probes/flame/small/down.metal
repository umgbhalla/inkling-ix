// gemm_step with 8 rows per threadgroup instead of 16, for the 64-row controller matrices: 8 groups instead of 4.
#include "common.h"
struct GemmArgs { uint cols, round, stride, tokens; };
// A threadgroup computes R rows for T tokens. Each of the 16 SIMD groups
// owns one original dense chain, across all the 8 by 8 output tiles.
template <uint R, uint T>
kernel void small_chains(device const bfloat *W [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant GemmArgs &a [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]], uint p [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    device const bfloat *w = W + ulong(group.x) * R * a.cols;
    device const float *in = x + group.y * T * a.stride;
    simdgroup_float8x8 part[R / 8][T / 8];
    UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++)
        part[i][j] = simdgroup_float8x8(0);
    for (uint b = p * 16; b < a.cols; b += 256) UNROLL for (uint c = b; c < b + 16; c += 8) {
        simdgroup_float8x8 u[T / 8];
        UNROLL for (uint j = 0; j < T / 8; j++) simdgroup_load(u[j], in + j * 8 * a.stride + c, a.stride);
        UNROLL for (uint i = 0; i < R / 8; i++) {
            simdgroup_bfloat8x8 v;
            simdgroup_load(v, w + i * 8 * a.cols + c, a.cols, ulong2(0), true);
            UNROLL for (uint j = 0; j < T / 8; j++)
                simdgroup_multiply_accumulate(part[i][j], u[j], v, part[i][j]);
        }
    }
    threadgroup float2 sums[16][R / 8][T / 8][32];
    UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++)
        sums[p][i][j][lane] = mine(part[i][j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One SIMD group per output tile folds its chains in ascending order.
    uint i = p / (T / 8), j = p % (T / 8);
    if (i >= R / 8) return;
    uint t = group.y * T + j * 8 + lane % 8 / 2 + lane / 16 * 4;
    uint col = group.x * R + i * 8 + lane % 2 * 2 + lane / 8 % 2 * 4;
    // A short step masks its unused tokens. Prompt gemm stores the padded tile.
    if (T == 8 && t >= a.tokens) return;
    float2 result = 0;
    UNROLL for (uint k = 0; k < 16; k++) result += sums[k][i][j][lane];
    if (a.round) result = float2(bf(result.x), bf(result.y));
    *(device float2 *)(y + t * a.stride + col) = result;
}
template [[host_name("gemm_step8")]] kernel void small_chains<8, 8>(
    device const bfloat *, device const float *, device float *, constant GemmArgs &, uint2, uint, uint);
