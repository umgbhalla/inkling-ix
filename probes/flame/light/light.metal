// Recompute the same rounded SwiGLU, retain both device outputs, and
// consume the private values in the unchanged quantizer.
inline float activation(device const float *h, device const float *gamma, uint i) {
    float g = h[2 * i], u = h[2 * i + 1];
    return ACTIVATION_EXPRESSION;
}

kernel void light_nv(device const float *h [[buffer(0)]], device const float *gamma [[buffer(1)]],
                     device float *act [[buffer(2)]], device float *y [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]], uint b [[thread_position_in_threadgroup]],
                     uint blocks [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint group [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float peaks[5];
    float in[16];
    for (uint j = 0; j < 16; ++j) {
        uint i = (row * blocks + b) * 16 + j;
        in[j] = activation(h, gamma, i);
        act[i] = in[j];
    }
    NV_BODY
}

kernel void light_mx(device const float *h [[buffer(0)]], device const float *gamma [[buffer(1)]],
                     device float *act [[buffer(2)]], device float *y [[buffer(3)]],
                     uint b [[thread_position_in_grid]]) {
    float in[32];
    for (uint j = 0; j < 32; ++j) {
        uint i = b * 32 + j;
        in[j] = activation(h, gamma, i);
        act[i] = in[j];
    }
    MX_BODY
}

// One fixed grid of 512 logical lanes [S], reshaped across groups.
kernel void light_grid(device const float *h [[buffer(0)]], device const float *gamma [[buffer(1)]],
                       device float *act [[buffer(2)]], uint tid [[thread_position_in_grid]],
                       uint stride [[threads_per_grid]]) {
    for (uint i = tid; i < 9216; i += stride) swiglu_row(h, gamma, act, i);
}

// Produce the exact saved attention residual from many groups without
// including a projection in the input-age contrast.
kernel void light_copy(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    dst[i] = src[i];
}

// One SIMD group owns one independent block. The only cross-lane
// operation is max(abs(x)) over finite inputs, preserving every tie.
kernel void light_mx_simd(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    float v = x[i];
    float peak = simd_max(abs(v));
    int ex;
    float m = frexp(peak / 448.0f, ex);
    int k = clamp(m > 0.5f ? ex : ex - 1, -127, 127);
    y[i] = ldexp(e4m3(ldexp(v, -k)), k);
}
