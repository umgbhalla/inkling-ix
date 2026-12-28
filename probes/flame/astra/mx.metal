kernel void mx_simd(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    uint group [[threadgroup_position_in_grid]], uint width [[threads_per_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint i=group*width+sg*32+lane;
    float v=x[i], peak=simd_max(abs(v));
    int ex;
    float m=frexp(peak / 448.0f, ex);
    int k=clamp(m > 0.5f ? ex : ex - 1, -127, 127);
    y[i]=ldexp(e4m3(ldexp(v,-k)),k);
}

kernel void save_words(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    dst[i]=src[i];
}
