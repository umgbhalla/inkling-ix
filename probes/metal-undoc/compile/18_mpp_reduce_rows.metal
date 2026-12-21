#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 2>> A,
             tensor<device half, dextents<int32_t, 2>> B,
             tensor<device float, dextents<int32_t, 2>> C,
             uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, 16);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tC = C.static_slice<32, 64>(tgid.x * 32, tgid.y * 64);
    auto cT = op.get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
    auto rT = op.get_row_reduction_destination_cooperative_tensor<decltype(A), decltype(B), float>();
    op.run(A.slice(0, 0), B.slice(0, 0), tC);
    mpp::tensor_ops::reduce_rows(cT, rT, mpp::tensor_ops::reduction_operation::sum, 0.0f);
}
