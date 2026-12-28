// L15-L17 [S]. Appended to the preparation kernel in build.sh.
// One SIMD group per original chain, two chains per threadgroup.
kernel void scores_by_chain(device const float4 *q [[buffer(0)]],
                            device const ushort4 *K [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device float *score [[buffer(3)]],
                            device float *tops [[buffer(4)]],
                            constant AttentionAllArgs &a [[buffer(5)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint idx = 2 * group + sg, head = idx / 8, kv = head / 3;
    float4 qv = q[head * 32 + lane];
    float top = -INFINITY;
    #pragma clang loop unroll_count(4)
    for (uint j = a.first + idx % 8; j <= a.pos; j += 8) {
        uint row = a.dynamic ? j : j % RING;
        float4 kf = widen(K[(row * 8 + kv) * 32 + lane]);
        float s = simd_sum(dot(qv, kf)) / sqrt(128.0f);
        uint dist = a.pos - j;
        if (dist < 1024) s += bias[head * 1024 + dist];
        if (lane == 0) score[head * a.cap + (j - a.first)] = s;
        top = max(top, s);
    }
    if (lane == 0) tops[idx] = top;
}

kernel void values_by_chain(device const ushort4 *V [[buffer(0)]],
                            device const float *score [[buffer(1)]],
                            device const float *tops [[buffer(2)]],
                            device float *zs [[buffer(3)]],
                            device float4 *accs [[buffer(4)]],
                            constant AttentionAllArgs &a [[buffer(5)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint idx = 2 * group + sg, head = idx / 8, kv = head / 3;
    float top = tops[idx];
    for (uint i = 0; i < 8; i++) top = max(top, tops[head * 8 + i]);
    float z = 0;
    float4 acc = 0;
    #pragma clang loop unroll_count(4)
    for (uint j = a.first + idx % 8; j <= a.pos; j += 8) {
        uint row = a.dynamic ? j : j % RING;
        float e = exp(score[head * a.cap + (j - a.first)] - top);
        z += e;
        acc = fma(float4(e), widen(V[(row * 8 + kv) * 32 + lane]), acc);
    }
    if (lane == 0) zs[idx] = z;
    accs[idx * 32 + lane] = acc;
}

kernel void join_chains(device const float *tops [[buffer(0)]],
                        device const float *zs [[buffer(1)]],
                        device const float4 *accs [[buffer(2)]],
                        device const float *sink [[buffer(3)]],
                        device const float4 *gate [[buffer(4)]],
                        device float4 *out [[buffer(5)]],
                        uint head [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    float top = tops[head * 8], z = 0;
    float4 acc = 0;
    for (uint i = 0; i < 8; i++) {
        uint idx = head * 8 + i;
        top = max(top, tops[idx]);
        z += zs[idx];
        acc += accs[idx * 32 + lane];
    }
    float open = sigmoid(top + log(z) - sink[head]);
    float4 g = gate[head * 32 + lane], o = acc / z * open;
    out[head * 32 + lane] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                                   bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}
