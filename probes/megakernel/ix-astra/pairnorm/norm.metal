// L4 [S]. The build pins the square-add to either two operations or one fma.
// Test the original pair_norm on rounding witnesses before choosing the variant.
kernel void message_MODE(device const float *m [[buffer(0)]], device float *out [[buffer(1)]],
                         uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    float values[9], sum = 0;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 9; k++) {
        float v = m[tid + k * 256];
        values[k] = v;
        sum = SQUARE_ADD;
    }
    sum = simd_sum(sum);
    if (simd_is_first()) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0;
    for (uint i = 0; i < 8; i++) sum += partial[i];
    float gain = 1.0f / sqrt(sum / H + EPS);
    for (uint k = 0; k < 9; k++) out[tid + k * 256] = bf(values[k] * gain);
}

// RESIDUAL PREFIX
    u[c.x] = uS[c.x];
    u[c.y] = uS[c.y];
    u[c.z] = uS[c.z];
    threadgroup float partial[8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float values[9];
    if (tid < 256) {
        float sum = 0;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 9; k++) {
            float v = uS[tid + k * 256];
            values[k] = v;
            sum = SQUARE_ADD;
        }
        sum = simd_sum(sum);
        if (simd_is_first()) partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
        float sum = 0;
        for (uint i = 0; i < 8; i++) sum += partial[i];
        float gain = 1.0f / sqrt(sum / H + EPS);
        for (uint k = 0; k < 9; k++) out[tid + k * 256] = bf(values[k] * gain);
    }
}
