#include <metal_stdlib>
using namespace metal;

kernel void k(tensor<device half, extents<int, 64, 32>> A,
             tensor<device float, extents<int, 64, 32>> C) {
    auto s = A.slice<64, 32>(0, 0);
    C[0, 0] = float(s[0, 0]) + float(A[1, 1]);
}
