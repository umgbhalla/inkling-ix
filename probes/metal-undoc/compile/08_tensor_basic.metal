#include <metal_stdlib>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 2>> A,
             tensor<device half, dextents<int32_t, 2>> B,
             tensor<device float, dextents<int32_t, 2>> C,
             uint2 tgid [[threadgroup_position_in_grid]]) {
    auto mA = A.slice(0, tgid.y * 8);
    auto mB = B.slice(tgid.x * 8, 0);
    auto mC = C.slice(tgid.x * 8, tgid.y * 8);
    auto sA = A.static_slice<8, 8>(0, 0);
    auto sB = B.static_slice<8, 8>(0, 0);
    auto sC = C.static_slice<8, 8>(0, 0);
    half a = sA(0, 0);
    half b = sB(0, 0);
    sC(0, 0) = float(a) * float(b);
    int e = A.get_extent(0);
    int s = A.get_stride(0);
    C(1, 1) = float(e + s);
}
