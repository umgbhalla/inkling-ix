    // Keep the production sum tree, (0+4, 2+6) and (1+5, 3+7).
    // Each lane reads and rewrites only its own slot until the second barrier.
    threadgroup float2 partial[4][16][32];
    threadgroup float norm[4][8];
    uint rep = ((mrow & 3) << 1) | ((mrow & 4) ? 16 : 0);
    if (sg >= 4) {
        UNROLL for (uint c = 0; c < 16; c++) partial[sg-4][c][lane] = mine(acc[c]);
        if (lane == rep) norm[sg-4][mrow] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 4) {
        UNROLL for (uint c = 0; c < 16; c++) {
            partial[sg][c][lane] = mine(acc[c]) + partial[sg][c][lane];
        }
        if (lane == rep) norm[sg][mrow] = z + norm[sg][mrow];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!rowValid) return;
    z = (norm[0][mrow] + norm[2][mrow]) + (norm[1][mrow] + norm[3][mrow]);
    float open = sigmoid(log(z) - sink[qt * a.stride + qhead]);
    device const float *gf = (device const float *)gate;
    device float *of = (device float *)out;
    uint base = qt * a.stride + qhead * 128;
    // Every SIMD group finishes two disjoint blocks of output columns.
    UNROLL for (uint ct = sg; ct < 16; ct += 8) {
        float2 e = (partial[0][ct][lane] + partial[2][ct][lane])
                 + (partial[1][ct][lane] + partial[3][ct][lane]);
        uint d0 = ct * 8 + col0, d1 = ct * 8 + col1;
        float o0 = e.x / z * open;
        float o1 = e.y / z * open;
        of[base + d0] = bf(o0 * sigmoid(gf[base + d0]));
        of[base + d1] = bf(o1 * sigmoid(gf[base + d1]));
    }
}
