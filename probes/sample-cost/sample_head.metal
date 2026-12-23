// Probe-only exact target head path: same dense_chain/head_dot order as engine head_screen.metal,
// plus the validated softcap + temperature + seeded Gumbel final score.
#include "common.h"

inline float gumbel_noise(uint row, uint pos, uint seed) {
    uint x = row * 0x9e3779b9u ^ pos * 0x85ebca6bu ^ seed;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    float u = clamp((float(x >> 8) + 0.5f) * (1.0f / 16777216.0f), 1.0e-7f, 0.9999999f);
    return -log(-log(u));
}
inline float final_score(float logit, uint row, uint pos, uint seed, float invT) {
    float c = 30.0f * metal::precise::tanh(logit * (1.0f / 30.0f));
    return c * invT + gumbel_noise(row, pos, seed);
}
inline float probe_head_dot(device const ushort4 *W, device const float4 *y, uint row,
                            uint cols, uint tid, threadgroup float *part) {
    uint lane = tid % 16;
    part[tid] = dense_chain(W + ulong(row) * (cols / 4) + lane * 4, y + lane * 4, cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    if (lane == 0) for (uint i = 0; i < 16; i++) s += part[tid + i];
    return s;
}
// Two rows per 32-thread group, same order as engine head_dot/full_fallback.
kernel void head_baseline_final_stock(device const ushort4 *W [[buffer(0)]],
                                      device const float4 *y [[buffer(1)]],
                                      device float *scores [[buffer(2)]],
                                      constant uint &K [[buffer(3)]],
                                      constant uint &pos [[buffer(4)]],
                                      constant uint &seed [[buffer(5)]],
                                      constant float &invT [[buffer(6)]],
                                      constant uint &rows [[buffer(7)]],
                                      uint gid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_position_in_threadgroup]]) {
    uint row = 2 * gid + tid / 16;
    threadgroup float part[32];
    float s = probe_head_dot(W, y, min(row, rows - 1), K, tid, part);
    if (tid % 16 == 0 && row < rows) scores[row] = final_score(s, row, pos, seed, invT);
}
// Dump the same Gumbel G for 7x16 candidate ids at positions basePos + slot.
kernel void probe_gumbel_slots(device const uint *ids [[buffer(0)]],
                              constant uint &basePos [[buffer(1)]],
                              constant uint &seed [[buffer(2)]],
                              device float *out [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    uint slot = gid / 16;
    out[gid] = gumbel_noise(ids[gid], basePos + slot, seed);
}
