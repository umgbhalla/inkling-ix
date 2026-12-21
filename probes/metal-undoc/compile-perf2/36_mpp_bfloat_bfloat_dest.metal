#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// bfloat x bfloat -> bfloat destination (64x32 tile, dynamic K).
kernel void mpp_bfloat_bfloat_dest(
    tensor<device bfloat, dextents<int32_t, 2>> A,
    tensor<device bfloat, dextents<int32_t, 2>> B,
    tensor<device bfloat, dextents<int32_t, 2>> C) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent));
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    op.run(A.slice(0, 0), B.slice(0, 0), C.slice(0, 0));
}
