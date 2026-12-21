#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// bfloat x uint4b -> float, static K=32.
kernel void mpp_uint4_bfloat_float_k32(
    tensor<device bfloat, dextents<int32_t, 2>> A,
    tensor<device uint4b_format, dextents<int32_t, 2>> B,
    tensor<device float, dextents<int32_t, 2>> C) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, 32);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, 0);
    auto mB = B.slice(0, 0);
    auto mC = C.slice(0, 0);
    op.run(mA, mB, mC);
}
