#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Chained matmul: op1 half*half->half cooperative dest becomes op2 left input.
// op1 32x32x16, op2 32x32x32 (single SIMD group required for cooperative inputs).
kernel void chain_half_half(
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> B1,
    tensor<device half, dextents<int32_t, 2>> B2,
    tensor<device half, dextents<int32_t, 2>> C1,
    tensor<device float, dextents<int32_t, 2>> C2) {
    constexpr auto desc1 = mpp::tensor_ops::matmul2d_descriptor(32, 32, 16);
    mpp::tensor_ops::matmul2d<desc1, execution_simdgroup> op1;
    auto mA = A.slice(0, 0);
    auto mB1 = B1.slice(0, 0);
    auto mC1 = C1.slice(0, 0);
    auto cT1 = op1.get_destination_cooperative_tensor<decltype(mA), decltype(mB1), half>();
    for (uint16_t i = 0; i < cT1.get_capacity(); ++i) {
        if (cT1.is_valid_element(i)) cT1[i] = half(0.0h);
    }
    op1.run(mA, mB1, cT1);

    constexpr auto desc2 = mpp::tensor_ops::matmul2d_descriptor(32, 32, 32);
    mpp::tensor_ops::matmul2d<desc2, execution_simdgroup> op2;
    auto lT2 = op2.get_left_input_cooperative_tensor<half, half, float>(cT1);
    auto rT2 = op2.get_right_input_cooperative_tensor<half, half, float>();
    auto mB2 = B2.slice(0, 0);
    rT2.load(mB2);
    auto cT2 = op2.get_destination_cooperative_tensor<decltype(lT2), decltype(rT2), float>();
    for (uint16_t i = 0; i < cT2.get_capacity(); ++i) {
        if (cT2.is_valid_element(i)) cT2[i] = 0.0f;
    }
    op2.run(lT2, rT2, cT2);
    cT2.store(C2.slice(0, 0));
    cT1.store(mC1);
}
