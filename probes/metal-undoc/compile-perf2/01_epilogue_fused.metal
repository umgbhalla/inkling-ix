#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// 64x32xK half*half -> float with fused bias + scale + clamp + SiLU-ish epilogue.
kernel void epilogue_fused(
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> B,
    tensor<device float, dextents<int32_t, 2>> bias,
    tensor<device float, dextents<int32_t, 2>> C,
    constant float &scale,
    uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent));
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, tgid.y * 64);
    auto mB = B.slice(tgid.x * 32, 0);
    auto mC = C.slice(tgid.x * 32, tgid.y * 64);
    auto mBias = bias.slice(tgid.x * 32, tgid.y * 64);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto bT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();

    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    bT.load(mBias);
    op.run(mA, mB, cT);

    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            float x = cT[i] + bT[i];
            x = x * scale;
            x = clamp(x, -8.0f, 8.0f);
            x = x / (1.0f + exp(-x));
            // keep a coordinate-dependent use so index is live in AIR
            cT[i] = x + 0.0f * float(idx[0] + idx[1]);
        }
    }
    cT.store(mC);
}
