#include <metal_stdlib>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 2>> A,
             tensor<device float, dextents<int32_t, 2>> C,
             uint2 tgid [[threadgroup_position_in_grid]]) {
    auto mA = A.slice(0, tgid.y * 8);
    auto mC = C.slice(tgid.x * 8, tgid.y * 8);
    half a = mA[0, 0];
    half b = A[1, 1];
    mC[0, 0] = float(a) + float(b);
    int e = mA.get_extent(0);
    int s = mA.get_stride(0);
    C[2, 2] = float(e + s);
}
