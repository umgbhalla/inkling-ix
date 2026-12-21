#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 2>> A,
             tensor<device half, dextents<int32_t, 2>> B,
             tensor<device float, dextents<int32_t, 2>> C) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent));
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto mA = A.slice(0, 0);
    auto mB = B.slice(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto colT = op.get_column_reduction_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    mpp::tensor_ops::reduce_columns(cT, colT, mpp::tensor_ops::reduction_operation::max,
        mpp::tensor_ops::reduction_operation_identity<float>::max_identity);
    bool compat = mpp::tensor_ops::is_iterator_compatible(cT, colT);
    for (uint16_t i = 0; i < colT.get_capacity(); ++i) {
        if (colT.is_valid_element(i)) C[0, 0] = colT[i];
    }
}
