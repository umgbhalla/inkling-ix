// D-SAMPLE target final kernels (T>0 only). Old greedy kernels in head_screen.metal are untouched.
// Compile with -ffp-contract=off (includes gumbel.h) so final_score has one expression everywhere.
#include "common.h"
#include "gumbel.h"

struct HeadScreenArgs { uint rows, nb; };
struct HeadBatchArgs { uint rows, nb, stride; };
struct HeadGatherArgs { uint cols; };
struct HeadFallbackArgs { uint cols, cap; };

// Same raw-logit bound as head_interval, then monotone softcap with conservative margin,
// same scale and Gumbel add as final_score.
// at: where the interval goes. row: the token id, which alone names the noise.
inline void head_interval_final(float s, float error, float norm, uint at, uint row,
                                uint pos, uint seed, float invT, device float *low, device float *high) {
    float e = nextafter(fma(error, norm, 0x1p-112f), INFINITY);
    float lo = nextafter(s - e, -INFINITY);
    float hi = nextafter(s + e, INFINITY);
    float tlo = lo * (1.0f / 30.0f);
    float thi = hi * (1.0f / 30.0f);
    float clo = nextafter(30.0f * IX_GUMBEL_TANH(tlo) - IX_TANH_MARGIN, -INFINITY);
    float chi = nextafter(30.0f * IX_GUMBEL_TANH(thi) + IX_TANH_MARGIN, INFINITY);
    float g = gumbel_noise(row, pos, seed);
    low[at] = clo * invT + g;
    high[at] = chi * invT + g;
}

// Fast-packed 5-bit screen with noise, buffer 8 = NoiseArgs.
kernel void head_screen5f_final(device const uchar *codes [[buffer(0)]],
                                device const ushort *scales [[buffer(1)]],
                                device const float *rowerr [[buffer(2)]],
                                device const float *y [[buffer(3)]],
                                device const float *hnorm [[buffer(4)]],
                                device float *low [[buffer(5)]],
                                device float *high [[buffer(6)]],
                                constant HeadScreenArgs &a [[buffer(7)]],
                                constant NoiseArgs &n [[buffer(8)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint lane [[thread_position_in_threadgroup]]) {
    if (row >= a.rows) return;
    device const uchar *cp = codes + ulong(row) * a.nb * 20;
    device const ushort *sp = scales + ulong(row) * a.nb;
    uint g = lane >> 2;
    uint c = lane & 3;
    float acc = 0.0f;
    for (uint bg = 0; bg < a.nb; bg += 8) {
        uint b = bg + g;
        if (b < a.nb) {
            device const uchar *p = cp + ulong(b) * 20 + c * 5;
            uint64_t raw = uint64_t(p[0]) | (uint64_t(p[1]) << 8) | (uint64_t(p[2]) << 16) |
                           (uint64_t(p[3]) << 24) | (uint64_t(p[4]) << 32);
            float sc = float(as_type<half>(sp[b]));
            uint hbase = b * 32 + c * 8;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                uint c5 = uint(raw >> (j * 5)) & 31u;
                int code = (c5 & 16u) ? int(c5) - 32 : int(c5);
                acc += y[hbase + j] * (float(code) * sc);
            }
        }
    }
    threadgroup float sm[32];
    sm[lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float s = 0.0f;
        for (uint i = 0; i < 32; ++i) s += sm[i];
        head_interval_final(s, rowerr[row], hnorm[0], row, row, n.pos, n.seed, n.invT, low, high);
    }
}

template <uint N>
kernel void head_screen_batch_final(device const uint *codes [[buffer(0)]],
                                    device const ushort *scales [[buffer(1)]],
                                    device const float *rowerr [[buffer(2)]],
                                    device const float *y [[buffer(3)]],
                                    device const float *hnorm [[buffer(4)]],
                                    device float *low [[buffer(5)]],
                                    device float *high [[buffer(6)]],
                                    constant HeadBatchArgs &a [[buffer(7)]],
                                    constant NoiseArgs &n [[buffer(8)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint lane [[thread_position_in_threadgroup]]) {
    if (row >= a.rows) return;
    uint c = lane % 4;
    float acc[N] = {};
    for (uint b = lane / 4; b < a.nb; b += 8) {
        ulong block = ulong(row) * a.nb + b;
        device const uint *p = codes + block * 5 + c;
        ulong raw = (ulong(p[0]) | (ulong(p[1]) << 32)) >> (8 * c);
        float scale = float(as_type<half>(scales[block]));
        float w[8];
        UNROLL for (uint j = 0; j < 8; j++) {
            uint bits = uint(raw >> (j * 5)) & 31;
            w[j] = float((bits & 16) ? int(bits) - 32 : int(bits)) * scale;
        }
        UNROLL for (uint t = 0; t < N; t++) {
            device const float4 *x = (device const float4 *)(y + t * a.stride + b * 32 + c * 8);
            UNROLL for (uint j = 0; j < 2; j++) {
                float4 v = x[j];
                UNROLL for (uint i = 0; i < 4; i++) acc[t] += v[i] * w[j * 4 + i];
            }
        }
    }
    threadgroup float partial[N][32];
    UNROLL for (uint t = 0; t < N; t++) partial[t][lane] = acc[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < N) {
        float s = 0;
        for (uint i = 0; i < 32; i++) s += partial[lane][i];
        head_interval_final(s, rowerr[row], hnorm[lane], lane * a.rows + row, row,
                            n.pos + lane, n.seed, n.invT, low, high);
    }
}

template [[host_name("head_screen_x2_final")]] kernel void head_screen_batch_final<2>(
    device const uint *, device const ushort *, device const float *, device const float *, device const float *,
    device float *, device float *, constant HeadBatchArgs &, constant NoiseArgs &, uint, uint);
template [[host_name("head_screen_x3_final")]] kernel void head_screen_batch_final<3>(
    device const uint *, device const ushort *, device const float *, device const float *, device const float *,
    device float *, device float *, constant HeadBatchArgs &, constant NoiseArgs &, uint, uint);
template [[host_name("head_screen_x4_final")]] kernel void head_screen_batch_final<4>(
    device const uint *, device const ushort *, device const float *, device const float *, device const float *,
    device float *, device float *, constant HeadBatchArgs &, constant NoiseArgs &, uint, uint);
template [[host_name("head_screen_x8_final")]] kernel void head_screen_batch_final<8>(
    device const uint *, device const ushort *, device const float *, device const float *, device const float *,
    device float *, device float *, constant HeadBatchArgs &, constant NoiseArgs &, uint, uint);

inline float sample_head_dot(device const ushort4 *W, device const float4 *y, uint row,
                             uint cols, uint tid, threadgroup float *part) {
    uint lane = tid % 16;
    part[tid] = dense_chain(W + ulong(row) * (cols / 4) + lane * 4, y + lane * 4, cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    if (lane == 0) for (uint i = 0; i < 16; i++) s += part[tid + i];
    return s;
}

kernel void head_gather_final(device const ushort4 *W [[buffer(0)]],
                              device const float4 *y [[buffer(1)]],
                              device const uint *ids [[buffer(2)]],
                              device const uint *ctrl [[buffer(3)]],
                              device float *cand [[buffer(4)]],
                              constant HeadGatherArgs &a [[buffer(5)]],
                              constant NoiseArgs &n [[buffer(6)]],
                              uint gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]]) {
    uint c = ctrl[0];
    if (ctrl[3] || ctrl[4] || 2 * gid >= c) return;
    uint i = 2 * gid + tid / 16;
    threadgroup float part[32];
    uint row = ids[min(i, c - 1)];
    float s = sample_head_dot(W, y, row, a.cols, tid, part);
    if (tid % 16 == 0 && i < c) cand[i] = final_score(s, row, n.pos, n.seed, n.invT);
}

kernel void head_full_fallback_final(device const ushort4 *W [[buffer(0)]],
                                     device const float4 *y [[buffer(1)]],
                                     device float *logits [[buffer(2)]],
                                     device const uint *ctrl [[buffer(3)]],
                                     constant HeadFallbackArgs &a [[buffer(4)]],
                                     constant NoiseArgs &n [[buffer(5)]],
                                     uint gid [[threadgroup_position_in_grid]],
                                     uint rows [[threadgroups_per_grid]],
                                     uint tid [[thread_position_in_threadgroup]]) {
    uint c = ctrl[0];
    if (ctrl[3] == 0 && ctrl[4] == 0 && c > 0 && c <= a.cap) return;
    if (2 * gid >= rows) return;
    uint row = 2 * gid + tid / 16;
    threadgroup float part[32];
    float s = sample_head_dot(W, y, min(row, rows - 1), a.cols, tid, part);
    if (tid % 16 == 0 && row < rows) logits[row] = final_score(s, row, n.pos, n.seed, n.invT);
}

kernel void argmax_part_final(device const float *logits [[buffer(0)]],
                              device float2 *part [[buffer(1)]],
                              constant uint &n [[buffer(2)]],
                              constant NoiseArgs &noise [[buffer(3)]],
                              uint g [[threadgroup_position_in_grid]],
                              uint lane [[thread_position_in_threadgroup]]) {
    float best = -INFINITY;
    uint id = 0xFFFFFFFF;
    for (uint i = g * 1024 + lane; i < min(n, (g + 1) * 1024); i += 32) {
        float v = final_score(logits[i], i, noise.pos, noise.seed, noise.invT);
        if (v > best || (v == best && i < id)) { best = v; id = i; }
    }
    float top = simd_max(best);
    id = simd_min(best == top ? id : 0xFFFFFFFF);
    if (lane == 0) part[g] = float2(top, as_type<float>(id));
}
