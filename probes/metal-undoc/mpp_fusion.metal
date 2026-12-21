#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void mpp_gemm_plain(tensor<device half, dextents<int32_t, 2>> A,
                           tensor<device half, dextents<int32_t, 2>> B,
                           tensor<device float, dextents<int32_t, 2>> C,
                           uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent));
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, tgid.y * 64);
  auto mB = B.slice(tgid.x * 32, 0);
  auto mC = C.slice(tgid.x * 32, tgid.y * 64);
  auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
  op.run(mA, mB, cT);
  cT.store(mC);
}

kernel void mpp_gemm_fused(tensor<device half, dextents<int32_t, 2>> A,
                           tensor<device half, dextents<int32_t, 2>> B,
                           tensor<device float, dextents<int32_t, 2>> C,
                           uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent));
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, tgid.y * 64);
  auto mB = B.slice(tgid.x * 32, 0);
  auto mC = C.slice(tgid.x * 32, tgid.y * 64);
  auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
  op.run(mA, mB, cT);
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      float v = cT[i] + 0.5f;
      cT[i] = max(v, 0.0f);
    }
  }
  cT.store(mC);
}

kernel void epilogue_relu_add(device const float* in [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float v = in[gid] + 0.5f;
  out[gid] = max(v, 0.0f);
}
