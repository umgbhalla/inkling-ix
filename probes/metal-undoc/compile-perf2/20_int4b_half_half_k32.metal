#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// half x int4b -> half, static K=32 (multiple of 32 required for sub-byte).
kernel void mpp_int4_half_half_k32(
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device int4b_format, dextents<int32_t, 2>> B,
    tensor<device half, dextents<int32_t, 2>> C) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, 32);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, 0);
    auto mB = B.slice(0, 0);
    auto mC = C.slice(0, 0);
    op.run(mA, mB, mC);
}
