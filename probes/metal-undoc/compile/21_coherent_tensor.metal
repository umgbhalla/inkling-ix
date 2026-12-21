#include <metal_stdlib>
using namespace metal;

kernel void k(tensor<device half, dextents<int32_t, 2>> A,
             device half *out [[buffer(0)]]) {
    auto s = A.slice(0, 0);
    out[0] = s(0, 0);
}
