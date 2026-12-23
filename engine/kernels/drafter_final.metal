// D-SAMPLE noisy drafter pick (T>0 only). Old greedy draft_pick in drafter.metal is untouched.
// Compile with -ffp-contract=off (includes gumbel.h).
#include "common.h"
#include "gumbel.h"

constant uint SLOTS = 8, BUCKETS = 1024;
struct PickFinalArgs { uint stride; float softcap; };

// Same candidate extraction and selector reduction as draft_pick; noise at buffer 9;
// slot k uses gumbel_noise(candidate_id, pos + k, seed), pos = anchor position + 1.
kernel void draft_pick_final(device const float2 *best [[buffer(0)]], device const ushort4 *head [[buffer(1)]],
                             device const float4 *y [[buffer(2)]], device const float4 *code [[buffer(3)]],
                             device const ushort4 *before [[buffer(4)]], device const ushort4 *after [[buffer(5)]],
                             device const uint *anchor [[buffer(6)]], device uint *out [[buffer(7)]],
                             constant PickFinalArgs &a [[buffer(8)]], constant NoiseArgs &n [[buffer(9)]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint ids[SLOTS - 1][16];
    threadgroup float score[16];
    threadgroup uint previous;
    if (sg < SLOTS - 1) {
        float2 mine[32];
        UNROLL for (uint i = 0; i < 32; i++) mine[i] = best[sg * BUCKETS + i * 32 + lane];
        for (uint r = 0; r < 16; r++) {
            uint k = 0;
            for (uint i = 1; i < 32; i++) if (mine[i].x > mine[k].x) k = i;
            float top = simd_max(mine[k].x);
            uint who = simd_min(mine[k].x == top ? lane : 32u), id = as_type<uint>(mine[k].y);
            if (lane == who) mine[k].x = -INFINITY;
            id = simd_max(lane == who ? id : 0u);
            if (lane == 0) ids[sg][r] = id;
        }
    }
    if (sg == 0 && lane == 0) previous = anchor[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint slot = 0; slot < SLOTS - 1; slot++) {
        uint id = ids[slot][sg], last = previous;
        float s = 0;
        for (uint i = lane; i < H / 4; i += 32)
            s += dot(widen(head[ulong(id) * (H / 4) + i]), y[slot * (a.stride / 4) + i]);
        UNROLL for (uint i = lane; i < 64; i += 32)
            s += dot(widen(after[ulong(id) * 64 + i]), widen(before[ulong(last) * 64 + i]) * code[slot * (a.stride / 4) + i]);
        s = simd_sum(s);
        if (a.softcap > 0) s = a.softcap * tanh(s / a.softcap);
        if (lane == 0) score[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane == 0) {
            uint k = 0;
            float bestV = -INFINITY;
            float maxS = -INFINITY;
            for (uint i = 0; i < 16; i++) {
                float scaled = score[i] * n.invT;
                if (scaled > maxS) maxS = scaled;
                float v = scaled + gumbel_noise(ids[slot][i], n.pos + slot, n.seed);
                if (v > bestV || (v == bestV && ids[slot][i] < ids[slot][k])) { bestV = v; k = i; }
            }
            float total = 0;
            for (uint i = 0; i < 16; i++) total += exp(score[i] * n.invT - maxS);
            float conf = exp(score[k] * n.invT - maxS) / total;
            previous = out[slot] = ids[slot][k];
            out[SLOTS - 1 + slot] = as_type<uint>(conf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
