#include "gumbel.h"

float test_from_words(uint h0, uint h1) { return gumbel_from_words(h0, h1); }
float test_noise(uint row, uint pos, uint seed) { return gumbel_noise(row, pos, seed); }
uint64_t test_hash(uint row, uint pos, uint seed) { return gumbel_hash64(row, pos, seed); }

// Old 32-bit clamp noise, negative control only.
float test_old_noise(uint row, uint pos, uint seed) {
    uint x = row * 0x9e3779b9u ^ pos * 0x85ebca6bu ^ seed;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    float u = ((float)(x >> 8) + 0.5f) * (1.0f / 16777216.0f);
    if (u < 1.0e-7f) u = 1.0e-7f;
    if (u > 0.9999999f) u = 0.9999999f;
    return -logf(-logf(u));
}

// Naive lower-half formula for the tiny-w cancellation check.
float test_naive_lower(uint h0, uint h1) {
    float w = (float)h1 * 0x1p-32f + ((float)h0 + 0.5f) * 0x1p-64f;
    float E = -logf(1.0f - w);
    return -logf(E);
}

// Exact one-logit event control: scan every tail row, skipping h1>=4096 (whose G<=20*log2
// < 13.863, below the minimum hot score 19.34961-3.80788 > 15.54), and compare the real G.
int test_tail_wins(uint rows, uint pos, uint seed, float gap) {
    float g0 = gumbel_noise(0, pos, seed);
    float threshold = gap + g0;
    for (uint r = 1; r < rows; r++) {
        uint64_t z = gumbel_hash64(r, pos, seed);
        uint h0 = (uint)z, h1 = (uint)(z >> 32);
        if (h1 >= 4096u) continue;
        if (gumbel_from_words(h0, h1) > threshold) return 1;
    }
    return 0;
}
