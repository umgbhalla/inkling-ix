#include <metal_stdlib>
using namespace metal;

kernel void k(device half *out [[buffer(0)]], device half *in [[buffer(1)]]) {
    thread tensor<half, extents<int, 8, 8>, tensor_inline> tile(in, extents<int, 8, 8>());
    tile[0, 0] = half(1.0h);
    out[0] = tile[0, 0];
}
