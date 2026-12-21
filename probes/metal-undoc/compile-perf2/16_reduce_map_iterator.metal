#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Iterator compatibility + map_iterator from destination to reduction tensor.
kernel void reduce_map_iterator(
    tensor<device half, dextents<int32_t, 2>> A,
    tensor<device half, dextents<int32_t, 2>> B,
    tensor<device float, dextents<int32_t, 1>> R,
    device float *compat [[buffer(3)]]) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(64, 32, 16);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto mA = A.slice(0, 0);
    auto mB = B.slice(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto rT = op.get_row_reduction_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool ok = mpp::tensor_ops::is_iterator_compatible(cT, rT);
    compat[0] = ok ? 1.0f : 0.0f;
    if (ok) {
        int16_t start_idx = 0;
        auto it = cT.get_iterator(start_idx);
        auto dst_it = rT.map_iterator(it);
        if (it.is_valid_element()) {
            compat[0] += 1.0f;
        }
        (void)dst_it;
    }
    mpp::tensor_ops::reduce_rows(cT, rT, mpp::tensor_ops::reduction_operation::sum, 0.0f);
    rT.store(R);
}
