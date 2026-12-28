// Continuation of attention_one after its KV, Q, bias and barrier.
// Each lane runs the complete FMA chain, in the order of B2's 16 matrix products.
    threadgroup float prob[4104];  // position 4096 and the rest of its aligned tile
    threadgroup float partial[8][128], denom[8];
    uint begin = a.first / 8, last = a.pos / 8;
    for (uint index = tid; index < (last - begin + 1) * 8; index += 1024) {
        uint j = begin * 8 + index;
        float e = 0;
        if (j >= a.first && j <= a.pos) {
            float dot = 0;
            if (j == a.pos) {
                UNROLL for (uint d = 0; d < 128; d++) dot = fma(qcur[d], kcur[d], dot);
            } else {
                uint row = dyn ? j : j % RING;
                device const ushort4 *key = (device const ushort4 *)(K + row * 1024 + kvbase);
                UNROLL for (uint d = 0; d < 32; d++) {
                    float4 x = float4(qcur[4*d], qcur[4*d+1], qcur[4*d+2], qcur[4*d+3]);
                    dot = chain(dot, x, widen(key[d]));
                }
            }
            float s = dot / sqrt(128.0f);
            if (a.pos - j < 1024) s += biasS[a.pos - j];
            e = exp(s);
        }
        prob[index] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One lane owns one output column of one absolute key-block chain.
    uint part = tid / 128, col = tid % 128, pair = (lane & 3) * 2;
    uint b = begin + ((part + 8 - begin % 8) % 8);
    float acc = 0, z = 0;
    for (; b < last; b += 8) {
        uint row = dyn ? b * 8 : (b * 8) % RING;
        uint p = (b - begin) * 8;
        z += prob[p + pair] + prob[p + pair + 1];
        UNROLL for (uint t = 0; t < 8; t++) {
            acc = fma(prob[p + t], widen(V[(row + t) * 1024 + kvbase + col]), acc);
        }
    }
    if (b == last) {
        uint p = (b - begin) * 8;
        z += prob[p + pair] + prob[p + pair + 1];
        UNROLL for (uint t = 0; t < 8; t++) {
            uint j = b * 8 + t, row = dyn ? j : j % RING;
            float v = j < a.pos ? widen(V[row * 1024 + kvbase + col]) : j == a.pos ? vcur[col] : 0;
            acc = fma(prob[p + t], v, acc);
        }
    }
    // B2's four column pairs live at lanes 0,1,8,9. Here they occupy lanes 0,1,2,3.
    z += simd_shuffle_xor(z, 1);
    z += simd_shuffle_xor(z, 2);
    if (col == 0) denom[part] = z;
    partial[part][col] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0) return;
    float sums[4], weights[4];
    UNROLL for (uint i = 0; i < 4; i++) {
        sums[i] = partial[i][col] + partial[i+4][col];
        weights[i] = denom[i] + denom[i+4];
    }
    acc = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    z = (weights[0] + weights[2]) + (weights[1] + weights[3]);
    float o = acc / z * sigmoid(log(z) - sink[head]);
    uint at = head * 128 + col;
    ((device float *)out)[at] = ApplyGate ? bf(o * sigmoid(((device const float *)gate)[at])) : o;
}
