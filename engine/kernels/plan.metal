#include "common.h"
struct Tile { uint expert, count, item[16]; };
constant uint SPAN = 128;

// Group all (token, slot) pairs of the chunk by expert and cut them into tiles. One thread per expert.
// Full tiles have 16 users (class 0). What is left over goes to the narrowest class that holds it: 16, 8, 4 or 2 users.
kernel void plan_rowpair(device const uint *ids [[buffer(0)]], device Tile *tiles [[buffer(1)]],
                         device uint *grid [[buffer(2)]], device uint *pairGrid [[buffer(3)]], constant uint2 &a [[buffer(4)]],  // tokens, stride
                         uint group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint e = group * 32 + lane;
    // The router picks distinct experts for each token. Each (token, expert)
    // therefore owns a nibble: a presence bit and the three-bit slot.
    // Pack eight tokens per word, up to 256 tokens in a chunk.
    threadgroup atomic_uint slots[32][128];
    uint blocks = (a.x + 7) / 8;
    for (uint b = 0; b < blocks; b++) atomic_store_explicit(&slots[b][e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = e; i < a.x * 8; i += 128) {
        uint token = i / 8, slot = i % 8, expert = ids[token * a.y + slot];
        if (expert < 128) {
            uint bits = (8u | slot) << (4 * (token % 8));
            atomic_fetch_or_explicit(&slots[token / 8][expert], bits, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint users = 0;
    for (uint b = 0; b < blocks; b++) {
        uint choices = atomic_load_explicit(&slots[b][e], memory_order_relaxed);
        users += popcount(choices & 0x88888888u);
    }
    uint left = users % 16, last = left > 8 ? 0 : left > 4 ? 1 : left > 2 ? 2 : 3;
    uint4 mine = uint4(users / 16, 0, 0, 0);
    if (left) mine[last]++;

    // Prefix within each SIMD group, then add the preceding groups.
    threadgroup uint4 need[4];
    uint4 before = simd_prefix_exclusive_sum(mine);
    if (lane == 31) need[group] = before + mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 first = uint4(3, 0, 1, 2) * SPAN + before, total = 0;
    UNROLL for (uint g = 0; g < 4; g++) {
        if (g < group) first += need[g];
        total += need[g];
    }

    // Consume the lowest occupied nibble first to preserve token order.
    uint k = 0;
    for (uint b = 0; b < blocks; b++) {
        uint choices = atomic_load_explicit(&slots[b][e], memory_order_relaxed);
        while (choices) {
            uint shift = ctz(choices) & ~3u;
            uint token = b * 8 + shift / 4, slot = (choices >> shift) & 7;
            choices &= ~(15u << shift);
            device Tile &t = tiles[k / 16 < mine[0] ? first[0] + k / 16 : first[last]];
            if (k % 16 == 0) {
                t.expert = e;
                t.count = min(16u, users - k);
            }
            uint end = k + 1 == users ? 16 : k % 16 + 1;
            for (uint j = k % 16; j < end; j++) t.item[j] = token * 8 + slot;
            k++;
        }
    }
    if (e == 0) {
        UNROLL for (uint c = 0; c < 4; c++) {
            grid[c * 3] = H / (c < 2 ? 16 : THIN_ROWS);  // rows per threadgroup
            grid[c * 3 + 1] = total[c];
            grid[c * 3 + 2] = 1;
            pairGrid[c * 3] = H / (c < 2 ? 32 : THIN_ROWS);
            pairGrid[c * 3 + 1] = total[c];
            pairGrid[c * 3 + 2] = 1;
        }
    }
}
