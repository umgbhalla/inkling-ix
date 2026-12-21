#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]], constant float *in [[buffer(1)]],
              uint tid [[thread_index_in_simdgroup]]) {
    float x = in[tid];
    float s = simd_sum(x);
    float p = simd_prefix_inclusive_sum(x);
    float sh = simd_shuffle_xor(x, 1u);
    uint b = simd_ballot(x > 0.0f);
    float m = simd_max(x);
    if (simd_is_first()) out[tid] = s + p + sh + float(b) + m;
}
