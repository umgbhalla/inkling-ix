#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]], constant float *in [[buffer(1)]],
              uint tid [[thread_index_in_simdgroup]]) {
    float x = in[tid];
    simd_vote v = simd_ballot(x > 0.0f);
    bool all = v.all();
    bool any = v.any();
    simd_vote::vote_t mask = static_cast<simd_vote::vote_t>(v);
    float b = simd_broadcast_first(x);
    float sh = simd_shuffle_down(x, 1u);
    float rot = simd_shuffle_rotate_up(x, 1u);
    float pre = simd_prefix_exclusive_sum(x);
    out[tid] = all ? (any ? float(mask) : b) : (sh + rot + pre);
}
