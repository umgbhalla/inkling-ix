#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 2>> A,
             tensor<device half, dextents<int32_t, 2>> B,
             tensor<device float, dextents<int32_t, 2>> C,
             constant uint &K, uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr int tilek = 16;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, tilek);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tC = C.slice(tgid.x * 32, tgid.y * 64);
    for (uint k = 0; k < K; k += tilek) {
        auto tA = A.slice(k, tgid.y * 64);
        auto tB = B.slice(tgid.x * 32, k);
        op.run(tA, tB, tC);
    }
}
