#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Expected FAIL: int4b_format cannot be a cooperative tensor input element type.
kernel void mpp_int4_coop_right_bad(
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> B,
    tensor<device half, dextents<int32_t, 2>> C) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 32);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto mA = A.slice(0, 0);
    auto lT = op.get_left_input_cooperative_tensor<half, int4b_format, half>();
    auto rT = op.get_right_input_cooperative_tensor<half, int4b_format, half>();
    lT.load(mA);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mA), half>();
    op.run(lT, rT, cT);
    cT.store(C.slice(0, 0));
}
