#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Expected FAIL: reduction destination must be stored to rank-1 tensor.
kernel void reduce_bad_rank(
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> B,
    tensor<device float, dextents<int32_t, 2>> C) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, 16);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto mA = A.slice(0, 0);
    auto mB = B.slice(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto rT = op.get_row_reduction_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    mpp::tensor_ops::reduce_rows(cT, rT, mpp::tensor_ops::reduction_operation::sum, 0.0f);
    rT.store(C.slice(0, 0));
}
