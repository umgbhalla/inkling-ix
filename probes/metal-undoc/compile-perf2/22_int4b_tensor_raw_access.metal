#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Compile-only probe: what does MSL allow on an int4b_format tensor? Its
// value_type maps to uchar storage; operator[] exposes raw storage bytes.
kernel void int4_raw_access(
    tensor<device int4b_format, dextents<int32_t, 2>> B,
    tensor<device uint8_t, dextents<int32_t, 2>> raw,
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> C) {
    int e0 = B.get_extent(0);
    int e1 = B.get_extent(1);
    int s0 = B.get_stride(0);
    int s1 = B.get_stride(1);
    uchar b00 = B[0, 0];
    raw[0, 0] = b00;
    raw[1, 0] = uchar(e0 + e1 + s0 + s1);
    // Validate int4b tensor still works as MPP right operand in same kernel.
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, 32);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, 0);
    auto mB = B.slice(0, 0);
    auto mC = C.slice(0, 0);
    op.run(mA, mB, mC);
}
