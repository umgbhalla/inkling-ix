#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Static extents variant of a 32x32x16 matmul (dims are [K,M], [N,K], [N,M]).
kernel void mpp_static_extents(
    tensor<device half, extents<int, 16, 32>> A,
    tensor<device half, extents<int, 32, 16>> B,
    tensor<device float, extents<int, 32, 32>> C) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 16);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto mA = A.slice<16, 32>(0, 0);
    auto mB = B.slice<32, 16>(0, 0);
    auto mC = C.slice<32, 32>(0, 0);
    op.run(mA, mB, mC);
}
