#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 4>> act,
             tensor<device half, dextents<int32_t, 4>> w,
             tensor<device half, dextents<int32_t, 4>> dst) {
    constexpr auto desc = mpp::tensor_ops::convolution2d_descriptor(
        int4(32, 8, 8, 1), int4(32, 8, 8, 1), int2(1, 1),
        mpp::tensor_ops::convolution2d_activation_layout::nhwc,
        mpp::tensor_ops::convolution2d_weights_layout::hwio,
        int2(1, 1), int2(1, 1), 2);
    mpp::tensor_ops::convolution2d<desc, execution_simdgroups<4>> op;
    op.run(act, w, dst);
}
