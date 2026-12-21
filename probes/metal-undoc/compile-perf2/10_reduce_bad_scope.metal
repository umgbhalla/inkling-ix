#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Expected FAIL: reduce_rows requires single SIMD group source layout.
kernel void reduce_bad_scope(
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> B,
    tensor<device float, dextents<int32_t, 1>> R) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, 16);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, 0);
    auto mB = B.slice(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto rT = op.get_row_reduction_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    mpp::tensor_ops::reduce_rows(cT, rT, mpp::tensor_ops::reduction_operation::sum, 0.0f);
    rT.store(R);
}
