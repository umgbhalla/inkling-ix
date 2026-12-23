// Shared seeded Gumbel noise for D-SAMPLE (Metal and CPU-test compatible).
// Hash 64 bits from (row, pos, seed); branch on the top bit before any float conversion;
// open midpoints (B+0.5)*2^-64 and ((~B)+0.5)*2^-64; compensated -log(1-w) without log1p.
#ifndef IX_GUMBEL_H
#define IX_GUMBEL_H

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#define IX_GUMBEL_LOG(x) metal::precise::log(x)
#define IX_GUMBEL_TANH(x) metal::precise::tanh(x)
#else
#include <stdint.h>
#include <math.h>
typedef uint32_t uint;
#define IX_GUMBEL_LOG(x) logf(x)
#define IX_GUMBEL_TANH(x) tanhf(x)
#endif

inline uint64_t gumbel_hash64(uint row, uint pos, uint seed) {
    uint64_t z = (uint64_t)row * 0x9e3779b97f4a7c15ULL
               ^ (uint64_t)pos * 0xbf58476d1ce4e5b9ULL
               ^ (uint64_t)seed * 0x94d049bb133111ebULL
               ^ 0xd1b54a32d192ed03ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float gumbel_from_words(uint h0, uint h1) {
    if ((h1 & 0x80000000u) == 0) {
        // lower half: w = (B + 0.5) * 2^-64, directly from the two words
        float w = (float)h1 * 0x1p-32f + ((float)h0 + 0.5f) * 0x1p-64f;
        float y = 1.0f - w;
        float E;
        if (y == 1.0f) {
            E = w;
        } else {
            float oneMinusY = 1.0f - y;
            float ratio = w / oneMinusY;
            float l = IX_GUMBEL_LOG(y);
            E = (-l) * ratio;
        }
        return -IX_GUMBEL_LOG(E);
    } else {
        // upper half: v = ((~B) + 0.5) * 2^-64 = 1 - w
        uint c0 = ~h0, c1 = ~h1;
        float v = (float)c1 * 0x1p-32f + ((float)c0 + 0.5f) * 0x1p-64f;
        float E = -IX_GUMBEL_LOG(v);
        return -IX_GUMBEL_LOG(E);
    }
}

inline float gumbel_noise(uint row, uint pos, uint seed) {
    uint64_t z = gumbel_hash64(row, pos, seed);
    return gumbel_from_words((uint)z, (uint)(z >> 32));
}


struct NoiseArgs { uint pos; uint seed; float invT; };
// Conservative screen tanh margin: 16*eps_f32*30 (Apple MSL tanh <=5 ULP, log <=4 ULP,
// correctly rounded arithmetic, FTZ permitted; 16*eps covers endpoints/multiplies).
#define IX_TANH_MARGIN 5.7220458984375e-5f
// Same expression in gather, fallback, argmax_part_final and screen cap bounds.
inline float final_score(float logit, uint row, uint pos, uint seed, float invT) {
    float c = 30.0f * IX_GUMBEL_TANH(logit * (1.0f / 30.0f));
    return c * invT + gumbel_noise(row, pos, seed);
}

#endif
