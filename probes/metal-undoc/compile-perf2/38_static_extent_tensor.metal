#include <metal_stdlib>
using namespace metal;

// Static extents + static slice for a plain tensor view (no MPP).
kernel void static_tensor_ref(
    tensor<device half, extents<int, 16, 32>> A,
    tensor<device float, extents<int, 16, 32>> C,
    uint2 tid [[thread_position_in_grid]]) {
    auto s = A.slice<16, 32>(0, 0);
    C[tid.x, tid.y] = float(s[tid.x, tid.y]);
}
