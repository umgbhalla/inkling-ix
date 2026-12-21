#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 2>> A,
             tensor<device half, dextents<int32_t, 2>> B,
             tensor<device float, dextents<int32_t, 2>> C) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, 16);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, 0);
    auto mB = B.slice(0, 0);
    auto lT = op.get_left_input_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto rT = op.get_right_input_cooperative_tensor<decltype(mA), decltype(mB), float>();
    lT.load(mA);
    rT.load(mB);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(lT, rT, cT);
    cT.store(C.slice(0, 0));
}
