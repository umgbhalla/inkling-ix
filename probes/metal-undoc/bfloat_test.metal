#include <metal_stdlib>
using namespace metal;
kernel void k(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
  simdgroup_matrix<bfloat, 8, 8> a = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(1.0f));
  simdgroup_matrix<bfloat, 8, 8> b = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(0.5f));
  simdgroup_matrix<float, 8, 8> c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_multiply_accumulate(c0, a, b, c0);
  out[gid] = c0.thread_elements()[0];
}
