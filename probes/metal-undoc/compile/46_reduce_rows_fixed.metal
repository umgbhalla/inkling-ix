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
    auto mC = C.slice(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto rT = op.get_row_reduction_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    mpp::tensor_ops::reduce_rows(cT, rT, mpp::tensor_ops::reduction_operation::sum, 0.0f);
    for (uint16_t i = 0; i < rT.get_capacity(); ++i) {
        if (rT.is_valid_element(i)) mC[0, 0] = rT[i];
    }
}
