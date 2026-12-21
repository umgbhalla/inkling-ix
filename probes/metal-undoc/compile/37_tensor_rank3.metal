#include <metal_stdlib>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 3>> A,
             device float *out [[buffer(0)]],
             uint3 tid [[thread_position_in_grid]]) {
    auto s = A.slice(tid.x * 4, tid.y * 4, 0);
    auto s2 = s.slice(0, 0, tid.z);
    out[0] = float(s2[0, 0, 0]) + float(s2.get_extent(0));
    out[1] = float(A[0, 0, 0]);
}
