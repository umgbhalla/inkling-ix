#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 2>> A,
             tensor<device half, dextents<int32_t, 2>> B,
             tensor<device float, dextents<int32_t, 2>> C,
             uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, false, true);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = A.static_slice<dynamic_extent, 64>(0, tgid.y * 64);
    auto tB = B.static_slice<32, dynamic_extent>(tgid.x * 32, 0);
    auto tC = C.static_slice<32, 64>(tgid.x * 32, tgid.y * 64);
    op.run(tA, tB, tC);
}
