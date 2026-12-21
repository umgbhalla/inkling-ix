#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Function-constant specialization selecting one of two MPP matmul descriptors.
constant bool USE_RELAXED [[function_constant(0)]];

kernel void fc_select_mpp(
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> B,
    tensor<device float, dextents<int32_t, 2>> C) {
    auto mA = A.slice(0, 0);
    auto mB = B.slice(0, 0);
    auto mC = C.slice(0, 0);
    if (USE_RELAXED) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, false, true);
        mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
        op.run(mA, mB, mC);
    } else {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, false, false);
        mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
        op.run(mA, mB, mC);
    }
}
