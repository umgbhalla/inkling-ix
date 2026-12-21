#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Column reduction (reduces across dim 1 / M) with max identity and rank-1 store.
kernel void reduce_columns_store(
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> B,
    tensor<device float, dextents<int32_t, 1>> Col) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, 16);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto mA = A.slice(0, 0);
    auto mB = B.slice(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto colT = op.get_column_reduction_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);
    mpp::tensor_ops::reduce_columns(cT, colT, mpp::tensor_ops::reduction_operation::max,
        mpp::tensor_ops::reduction_operation_identity<float>::max_identity);
    colT.store(Col);
}
