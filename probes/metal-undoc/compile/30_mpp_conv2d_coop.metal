#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 4>> act,
             tensor<device half, dextents<int32_t, 4>> w,
             tensor<device float, dextents<int32_t, 4>> dst) {
    constexpr auto desc = mpp::tensor_ops::convolution2d_descriptor(
        int4(32, 8, 8, 1), int4(32, 8, 8, 1), int2(1, 1));
    mpp::tensor_ops::convolution2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(act), decltype(w), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(act, w, cT);
    cT.store(dst);
}
