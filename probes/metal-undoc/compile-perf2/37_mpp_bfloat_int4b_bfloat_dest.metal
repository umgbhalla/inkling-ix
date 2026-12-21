#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// bfloat x int4b -> bfloat destination, static K=32.
kernel void mpp_bfloat_int4_bfloat_k32(
    tensor<device bfloat, dextents<int32_t, 2>> A,
    tensor<device int4b_format, dextents<int32_t, 2>> B,
    tensor<device bfloat, dextents<int32_t, 2>> C) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, 32);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    op.run(A.slice(0, 0), B.slice(0, 0), C.slice(0, 0));
}
