#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Coordinate-indexed epilogue: 1D per-column (N) and per-row (M) scaling via
// get_multidimensional_index on the destination cooperative tensor.
kernel void epilogue_coord(
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> B,
    tensor<device float, dextents<int32_t, 1>> col_scale,
    tensor<device float, dextents<int32_t, 1>> row_bias,
    tensor<device float, dextents<int32_t, 2>> C,
    uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent));
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, tgid.y * 64);
    auto mB = B.slice(tgid.x * 32, 0);
    auto mC = C.slice(tgid.x * 32, tgid.y * 64);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int col = idx[0] + int(tgid.x * 32);
            int row = idx[1] + int(tgid.y * 64);
            float x = cT[i] * col_scale[col] + row_bias[row];
            cT[i] = clamp(x, -6.0f, 6.0f);
        }
    }
    cT.store(mC);
}
