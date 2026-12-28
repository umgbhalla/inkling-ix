// Dense bf16 matrix products and the output argmax.
#include "common.h"

// Two rows per threadgroup, one chain per lane.
struct GemvArgs { uint cols, round; };
kernel void gemv(device const ushort4 *W [[buffer(0)]], device const float4 *x [[buffer(1)]],
                 device float *y [[buffer(2)]], constant GemvArgs &a [[buffer(3)]],
                 uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
    uint lane = tid % 16, row = group * 2 + tid / 16;
    threadgroup float part[32];
    part[tid] = dense_chain(W + ulong(row) * (a.cols / 4) + lane * 4, x + lane * 4, a.cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float s = 0;
        for (uint i = 0; i < 16; i++) s += part[tid + i];
        y[row] = a.round ? bf(s) : s;
    }
}

// gemv for a chunk of tokens: R rows by 16 tokens per SIMD group. Works on whole groups of 16 tokens; the scratch
// copies past the last token are read and written but never used.
struct GemmArgs { uint cols, round, stride, tokens; };
template <uint R>
kernel void gemm(device const bfloat *W [[buffer(0)]], device const float *x [[buffer(1)]],
                 device float *y [[buffer(2)]], constant GemmArgs &a [[buffer(3)]],
                 uint2 tile [[threadgroup_position_in_grid]]) {
    device const bfloat *w = W + ulong(tile.x) * R * a.cols;
    device const float *in = x + tile.y * 16 * a.stride;
    simdgroup_float8x8 total[2][R / 8];
    UNROLL for (uint k = 0; k < 2; k++) UNROLL for (uint i = 0; i < R / 8; i++) total[k][i] = simdgroup_float8x8(0);
    for (uint p = 0; p < 16; p++) {
        simdgroup_float8x8 part[2][R / 8];
        UNROLL for (uint k = 0; k < 2; k++) UNROLL for (uint i = 0; i < R / 8; i++) part[k][i] = simdgroup_float8x8(0);
        for (uint b = p * 16; b < a.cols; b += 256) UNROLL for (uint c = b; c < b + 16; c += 8) {
            simdgroup_float8x8 u[2];
            simdgroup_bfloat8x8 v[R / 8];
            UNROLL for (uint k = 0; k < 2; k++) simdgroup_load(u[k], in + k * 8 * a.stride + c, a.stride);
            UNROLL for (uint i = 0; i < R / 8; i++) simdgroup_load(v[i], w + i * 8 * a.cols + c, a.cols, ulong2(0), true);
            UNROLL for (uint k = 0; k < 2; k++) UNROLL for (uint i = 0; i < R / 8; i++)
                simdgroup_multiply_accumulate(part[k][i], u[k], v[i], part[k][i]);
        }
        UNROLL for (uint k = 0; k < 2; k++) UNROLL for (uint i = 0; i < R / 8; i++) mine(total[k][i]) += mine(part[k][i]);
    }
    UNROLL for (uint k = 0; k < 2; k++) UNROLL for (uint i = 0; i < R / 8; i++) {
        thread float2 &t = mine(total[k][i]);
        if (a.round) t = float2(bf(t.x), bf(t.y));
        simdgroup_store(total[k][i], y + (tile.y * 16 + k * 8) * a.stride + tile.x * R + i * 8, a.stride);
    }
}
template [[host_name("gemm_32")]] kernel void gemm<32>(device const bfloat *, device const float *, device float *, constant GemmArgs &, uint2);
template [[host_name("gemm_8")]] kernel void gemm<8>(device const bfloat *, device const float *, device float *, constant GemmArgs &, uint2);

// gemv for up to T tokens, one chain per lane like gemv, weights read once. For chunks too small to fill gemm.
template <uint T>
kernel void gemm_thin(device const ushort4 *W [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *y [[buffer(2)]], constant GemmArgs &a [[buffer(3)]],
                      uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
    uint lane = tid % 16, row = group * 2 + tid / 16;
    device const ushort4 *w = W + ulong(row) * (a.cols / 4) + lane * 4;
    device const float4 *in[T];
    float sum[T];
    UNROLL for (uint t = 0; t < T; t++) {
        in[t] = (device const float4 *)(x + t * a.stride) + lane * 4;
        sum[t] = 0;
    }
    for (uint b = 0; b < a.cols / 4; b += 64)
        UNROLL for (uint i = 0; i < 4; i++) {
            float4 v = widen(w[b + i]);
            UNROLL for (uint t = 0; t < T; t++) sum[t] = chain(sum[t], in[t][b + i], v);
        }
    threadgroup float part[T][32];
    UNROLL for (uint t = 0; t < T; t++) part[t][tid] = sum[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < min(T, a.tokens)) {
        float s = 0;
        for (uint i = 0; i < 16; i++) s += part[lane][tid - lane + i];
        y[lane * a.stride + row] = a.round ? bf(s) : s;
    }
}
template [[host_name("gemm_thin4")]] kernel void gemm_thin<4>(device const ushort4 *, device const float *, device float *, constant GemmArgs &, uint, uint);
template [[host_name("gemm_thin8")]] kernel void gemm_thin<8>(device const ushort4 *, device const float *, device float *, constant GemmArgs &, uint, uint);

// A threadgroup computes R rows for T tokens. Each of the 16 SIMD groups
// owns one original dense chain, across all the 8 by 8 output tiles.
template <uint R, uint T>
inline float2 gemm_chains_tile(device const bfloat *W, device const float *x,
                               uint cols, uint stride, uint tokens,
                               uint2 group, uint p, uint lane, threadgroup float2 *sums) {
    device const bfloat *w = W + ulong(group.x) * R * cols;
    device const float *in = x + group.y * T * stride;
    simdgroup_float8x8 part[R / 8][T / 8];
    UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++)
        part[i][j] = simdgroup_float8x8(0);
    for (uint b = p * 16; b < cols; b += 256) UNROLL for (uint c = b; c < b + 16; c += 8) {
        simdgroup_float8x8 u[T / 8];
        UNROLL for (uint j = 0; j < T / 8; j++) simdgroup_load(u[j], in + j * 8 * stride + c, stride);
        UNROLL for (uint i = 0; i < R / 8; i++) {
            simdgroup_bfloat8x8 v;
            simdgroup_load(v, w + i * 8 * cols + c, cols, ulong2(0), true);
            UNROLL for (uint j = 0; j < T / 8; j++)
                simdgroup_multiply_accumulate(part[i][j], u[j], v, part[i][j]);
        }
    }
    UNROLL for (uint i = 0; i < R / 8; i++) UNROLL for (uint j = 0; j < T / 8; j++)
        sums[(((p * (R / 8) + i) * (T / 8) + j) * 32) + lane] = mine(part[i][j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 result = 0;
    uint i = p / (T / 8), j = p % (T / 8);
    if (i < R / 8) {
        uint t = group.y * T + j * 8 + lane % 8 / 2 + lane / 16 * 4;
        if (T != 8 || t < tokens) {
            UNROLL for (uint k = 0; k < 16; k++)
                result += sums[(((k * (R / 8) + i) * (T / 8) + j) * 32) + lane];
        }
    }
    return result;
}

template <uint R, uint T>
kernel void gemm_chains(device const bfloat *W [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant GemmArgs &a [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]], uint p [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 sums[16][R / 8][T / 8][32];
    float2 result = gemm_chains_tile<R, T>(W, x, a.cols, a.stride, a.tokens, group, p, lane, &sums[0][0][0][0]);
    uint i = p / (T / 8), j = p % (T / 8);
    if (i >= R / 8) return;
    uint t = group.y * T + j * 8 + lane % 8 / 2 + lane / 16 * 4;
    uint col = group.x * R + i * 8 + lane % 2 * 2 + lane / 8 % 2 * 4;
    if (T == 8 && t >= a.tokens) return;
    if (a.round) result = float2(bf(result.x), bf(result.y));
    *(device float2 *)(y + t * a.stride + col) = result;
}
template [[host_name("gemm_step")]] kernel void gemm_chains<16, 8>(
    device const bfloat *, device const float *, device float *, constant GemmArgs &, uint2, uint, uint);
template [[host_name("gemm_step8")]] kernel void gemm_chains<8, 8>(
    device const bfloat *, device const float *, device float *, constant GemmArgs &, uint2, uint, uint);

// gemm_step for the output projection plus its static short conv and history write.
struct GemmConvArgs { uint cols, round, stride, tokens, pos; };
kernel void gemm_step_wo_conv(device const bfloat *W [[buffer(0)]], device const float *x [[buffer(1)]],
                              device float *out [[buffer(2)]], constant GemmConvArgs &a [[buffer(3)]],
                              device float *hist [[buffer(4)]], device const ushort4 *taps [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint p [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = 16, T = 8;
    threadgroup float2 sums[16][R / 8][T / 8][32];
    threadgroup float woS[8][16];
    float2 result = gemm_chains_tile<R, T>(W, x, a.cols, a.stride, a.tokens, group, p, lane, &sums[0][0][0][0]);
    uint i = p / (T / 8), j = p % (T / 8);
    uint t = group.y * T + j * 8 + lane % 8 / 2 + lane / 16 * 4;
    if (i < R / 8 && t < a.tokens) {
        if (a.round) result = float2(bf(result.x), bf(result.y));
        uint local = i * 8 + lane % 2 * 2 + lane / 8 % 2 * 4;
        woS[t][local] = result.x;
        woS[t][local + 1] = result.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint flat = p * 32 + lane;
    if (flat < a.tokens * 16) {
        uint tt = flat / 16, q = flat % 16;
        uint c = group.x * R + q;
        float now = woS[tt][q];
        float lag1 = 1 <= tt ? woS[tt - 1][q] : hist[((a.pos + tt - 1) % PAST) * H + c];
        float lag2 = 2 <= tt ? woS[tt - 2][q] : hist[((a.pos + tt - 2) % PAST) * H + c];
        float lag3 = 3 <= tt ? woS[tt - 3][q] : hist[((a.pos + tt - 3) % PAST) * H + c];
        finish_wo_channel(now, lag3, lag2, lag1, taps, hist, out, a.pos + tt, c, a.stride, tt);
    }
}
template [[host_name("gemm_prompt8")]] kernel void gemm_chains<8, 16>(
    device const bfloat *, device const float *, device float *, constant GemmArgs &, uint2, uint, uint);
template [[host_name("gemm_prompt32")]] kernel void gemm_chains<32, 16>(
    device const bfloat *, device const float *, device float *, constant GemmArgs &, uint2, uint, uint);

// Greedy pick, two steps. Ties go to the lower id. The final softcap is monotone, so it is skipped.
kernel void argmax_part(device const float *logits [[buffer(0)]], device float2 *part [[buffer(1)]],
                        constant uint &n [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                        uint lane [[thread_position_in_threadgroup]]) {
    float best = -INFINITY;
    uint id = 0xFFFFFFFF;
    for (uint i = g * 1024 + lane; i < min(n, (g + 1) * 1024); i += 32)
        if (logits[i] > best) { best = logits[i]; id = i; }
    float top = simd_max(best);
    id = simd_min(best == top ? id : 0xFFFFFFFF);
    if (lane == 0) part[g] = float2(top, as_type<float>(id));
}
kernel void argmax_final(device const float2 *part [[buffer(0)]], device uint *token [[buffer(1)]],
                         device uint *log [[buffer(2)]], constant uint2 &a [[buffer(3)]],
                         uint tid [[thread_position_in_grid]]) {
    float best = -INFINITY;
    uint id = 0;
    for (uint g = 0; g < a.x; g++)
        if (part[g].x > best) { best = part[g].x; id = as_type<uint>(part[g].y); }
    token[0] = id;
    log[a.y] = id;
}
