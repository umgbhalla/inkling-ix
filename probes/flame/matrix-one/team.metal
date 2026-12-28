// Finish the newest tile from private convolved KV. No other head needs to finish
// writing the current row before we can read the tile. Pad incomplete tiles with zero.
    threadgroup bfloat lastK[1024], lastV[1024];
    uint begin = a.first / 8, last = a.pos / 8;
    if (tid < 128) {
        uint here = (a.pos % 8) * 128 + tid;
        lastK[here] = bfloat(kcur[tid]);
        lastV[here] = bfloat(vcur[tid]);
    }
    for (uint i = tid; i < 1024; i += Team * 32) {
        uint j = last * 8 + i / 128;
        if (j == a.pos) continue;
        uint source = (Global ? j : j % RING) * 1024 + kvbase + i % 128;
        lastK[i] = j < a.pos ? as_type<bfloat>(K[source]) : bfloat(0);
        lastV[i] = j < a.pos ? as_type<bfloat>(V[source]) : bfloat(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // B2's register layout. Only the first matrix row supplies scores.
    uint row = ((lane & 7) >> 1) + ((lane & 16) ? 4 : 0);
    uint col = 2 * (((lane & 8) ? 2 : 0) + (lane & 1));
    constexpr uint Room = Team == 8 ? 128 : Global ? 4104 : 1032;
    threadgroup float prob[Room], partial[8][128], denom[8];
    device const bfloat *keys = (device const bfloat *)K + kvbase;
    device const bfloat *vals = (device const bfloat *)V + kvbase;
    simdgroup_float8x8 query[16];
    UNROLL for (uint d = 0; d < 16; d++) {
        mine(query[d]) = float2(qcur[8*d + col], qcur[8*d + col + 1]);
    }
    for (uint b = begin + sg; b <= last; b += Team) {
        uint base = (Global ? b * 8 : b * 8 % RING) * 1024;
        simdgroup_float8x8 s = simdgroup_float8x8(0.f);
        UNROLL for (uint d = 0; d < 16; d++) {
            simdgroup_bfloat8x8 km;
            if (b == last) simdgroup_load(km, lastK + d * 8, 128, ulong2(0), true);
            else simdgroup_load(km, keys + base + d * 8, 1024, ulong2(0), true);
            simdgroup_multiply_accumulate(s, query[d], km, s);
        }
        if (row == 0) {
            float2 dot = mine(s);
            UNROLL for (uint i = 0; i < 2; i++) {
                uint j = b * 8 + col + i;
                float e = 0;
                if (j >= a.first && j <= a.pos) {
                    float score = dot[i] / sqrt(128.0f);
                    if (a.pos - j < 1024) score += biasS[a.pos - j];
                    e = exp(score);
                }
                prob[(b - begin) * 8 + col + i] = e;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each chain sees every eighth tile, starting at its absolute block residue.
    uint part = MatrixValues ? sg % 8 : tid / (4 * Team);
    uint start = begin + (part + 8 - begin % 8) % 8;
    float z = 0;
    if (MatrixValues) {
        constexpr uint Count = 128 / Team;
        uint offset = (sg / 8) * Count * 8;
        simdgroup_float8x8 acc[Count];
        UNROLL for (uint d = 0; d < Count; d++) acc[d] = simdgroup_float8x8(0.f);
        for (uint b = start; b <= last; b += 8) {
            uint base = (Global ? b * 8 : b * 8 % RING) * 1024;
            uint p = (b - begin) * 8 + col;
            simdgroup_float8x8 weights;
            mine(weights) = float2(prob[p], prob[p+1]);
            z += prob[p] + prob[p+1];
            UNROLL for (uint d = 0; d < Count; d++) {
                simdgroup_bfloat8x8 vm;
                if (b == last) simdgroup_load(vm, lastV + offset + 8*d, 128);
                else simdgroup_load(vm, vals + base + offset + 8*d, 1024);
                simdgroup_multiply_accumulate(acc[d], weights, vm, acc[d]);
            }
        }
        z += simd_shuffle_xor(z, 1);
        z += simd_shuffle_xor(z, 8);
        if (sg < 8 && lane == 0) denom[part] = z;
        if (row == 0) UNROLL for (uint d = 0; d < Count; d++) {
            uint c = offset + 8*d + col;
            partial[part][c] = mine(acc[d]).x;
            partial[part][c+1] = mine(acc[d]).y;
        }
    } else {
        constexpr uint Width = 32 / Team;
        uint c = (tid * Width) % 128, pair = (lane & 3) * 2;
        float acc[Width] = {};
        for (uint b = start; b <= last; b += 8) {
            uint base = (Global ? b * 8 : b * 8 % RING) * 1024;
            uint p = (b - begin) * 8;
            z += prob[p+pair] + prob[p+pair+1];
            UNROLL for (uint t = 0; t < 8; t++) {
                UNROLL for (uint d = 0; d < Width; d++) {
                    float v = b == last ? float(lastV[t*128 + c+d]) : float(vals[base + t*1024 + c+d]);
                    acc[d] = fma(prob[p+t], v, acc[d]);
                }
            }
        }
        z += simd_shuffle_xor(z, 1);
        z += simd_shuffle_xor(z, 2);
        if (c == 0) denom[part] = z;
        UNROLL for (uint d = 0; d < Width; d++) partial[part][c+d] = acc[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 128) return;
    float sums[4], weights[4];
    UNROLL for (uint i = 0; i < 4; i++) {
        sums[i] = partial[i][tid] + partial[i+4][tid];
        weights[i] = denom[i] + denom[i+4];
    }
    float acc = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    z = (weights[0] + weights[2]) + (weights[1] + weights[3]);
    float o = acc / z * sigmoid(log(z) - sink[head]);
    uint at = head * 128 + tid;
    ((device float *)out)[at] = ApplyGate ? bf(o * sigmoid(((device const float *)gate)[at])) : o;
}
