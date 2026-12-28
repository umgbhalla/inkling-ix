// Matrix-form 5-bit certified head screen for 4/8-token checks.
// Decodes the existing 20 B/block fast-packed 5-bit table into a shared K32x8
// float tile, then uses float 8x8 simdgroup matrix products (f32 accumulation)
// to score all up to 8 tokens at once. 512 threads/group, 16 SIMD groups,
// each SIMD group owns 8 vocabulary rows, so one group covers 128 rows.
#include "common.h"

struct HeadMatrixArgs { uint rows, nb, yStride, tokens; };

inline void head_matrix_interval(float s, float error, float norm,
                                 device float *low, device float *high, uint idx) {
    float e = nextafter(fma(error, norm, 0x1p-112f), INFINITY);
    low[idx] = nextafter(s - e, -INFINITY);
    high[idx] = nextafter(s + e, INFINITY);
}

kernel void head_screen_matrix(device const uchar *codes [[buffer(0)]],
                               device const ushort *scales [[buffer(1)]],
                               device const float *rowerr [[buffer(2)]],
                               device const float *y [[buffer(3)]],
                               device const float *hnorm [[buffer(4)]],
                               device float *low [[buffer(5)]],
                               device float *high [[buffer(6)]],
                               constant HeadMatrixArgs &a [[buffer(7)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    // Per SIMD group: 16 * 32 * 8 * 4 B = 16 KiB total for the threadgroup.
    threadgroup float tile[16][32][8];
    uint base = group * 128 + sg * 8;
    uint rl = lane / 4;       // row within this SIMD group's 8 rows
    uint chunk = lane % 4;    // 8-code chunk within the 32-code block
    uint row = base + rl;
    bool valid = row < a.rows;
    device const uchar *cp = valid ? codes + ulong(row) * a.nb * 20 : codes;
    device const ushort *sp = valid ? scales + ulong(row) * a.nb : scales;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint b = 0; b < a.nb; b++) {
        uint64_t raw = 0;
        if (valid) {
            device const uchar *q = cp + ulong(b) * 20 + chunk * 5;
            raw = uint64_t(q[0]) | (uint64_t(q[1]) << 8) | (uint64_t(q[2]) << 16) |
                  (uint64_t(q[3]) << 24) | (uint64_t(q[4]) << 32);
        }
        float sc = valid ? float(as_type<half>(sp[b])) : 0.0f;
        UNROLL for (uint j = 0; j < 8; j++) {
            uint c5 = uint(raw >> (j * 5)) & 31u;
            int code = (c5 & 16u) ? int(c5) - 32 : int(c5);
            tile[sg][chunk * 8 + j][rl] = valid ? float(code) * sc : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint j = 0; j < 4; j++) {
            simdgroup_float8x8 A, B;
            simdgroup_load(A, y + b * 32u + j * 8u, a.yStride);
            simdgroup_load(B, &tile[sg][j * 8][0], 8);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    float2 s = mine(C);
    uint t = lane % 8 / 2 + lane / 16 * 4;
    uint col = lane % 2 * 2 + lane / 8 % 2 * 4;
    if (t < a.tokens) {
        uint r0 = base + col;
        if (r0 < a.rows)
            head_matrix_interval(s.x, rowerr[r0], hnorm[t], low, high, t * a.rows + r0);
        if (r0 + 1 < a.rows)
            head_matrix_interval(s.y, rowerr[r0 + 1], hnorm[t], low, high, t * a.rows + r0 + 1);
    }
}
