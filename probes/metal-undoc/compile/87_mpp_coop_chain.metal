#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 2>> A,
             tensor<device half, dextents<int32_t, 2>> B,
             tensor<device half, dextents<int32_t, 2>> C,
             tensor<device float, dextents<int32_t, 2>> D) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 16);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op1;
    auto mA = A.slice(0, 0);
    auto mB = B.slice(0, 0);
    auto cT1 = op1.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    op1.run(mA, mB, cT1);

    constexpr auto desc2 = mpp::tensor_ops::matmul2d_descriptor(32, 32, 32);
    mpp::tensor_ops::matmul2d<desc2, execution_simdgroup> op2;
    auto lT2 = op2.get_left_input_cooperative_tensor<half, half, float>(cT1);
    auto rT2 = op2.get_right_input_cooperative_tensor<half, half, float>();
    auto mB2 = B.slice(0, 0);
    rT2.load(mB2);
    auto cT2 = op2.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op2.run(lT2, rT2, cT2);
    cT2.store(D.slice(0, 0));
    cT1.store(C.slice(0, 0));
}
