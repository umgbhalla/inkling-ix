#include <metal_stdlib>
using namespace metal;

// Minimal simdgroup 8x8 fp16 GEMM probe (compile-only), 2x2 tiles per simdgroup.
kernel void sg_gemm(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& K [[buffer(3)]],
    constant int& N [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
  constexpr int TM = 64, TN = 64, TK = 16;
  simdgroup_half8x8 a0, a1, b0, b1;
  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  int warp = tid / 32;
  int m0 = tgid.y * TM + (warp / 2) * 32;
  int n0 = tgid.x * TN + (warp % 2) * 32;
  for (int k0 = 0; k0 < K; k0 += TK) {
    simdgroup_load(a0, A + (m0 + 0) * K + k0, K);
    simdgroup_load(a1, A + (m0 + 8) * K + k0, K);
    simdgroup_load(b0, B + k0 * N + (n0 + 0), N);
    simdgroup_load(b1, B + k0 * N + (n0 + 8), N);
    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
  }
  simdgroup_store(acc00, C + (m0 + 0) * N + (n0 + 0), N);
  simdgroup_store(acc01, C + (m0 + 0) * N + (n0 + 8), N);
  simdgroup_store(acc10, C + (m0 + 8) * N + (n0 + 0), N);
  simdgroup_store(acc11, C + (m0 + 8) * N + (n0 + 8), N);
}
