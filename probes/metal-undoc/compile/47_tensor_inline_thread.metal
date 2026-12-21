#include <metal_stdlib>
using namespace metal;

kernel void k(device half *out [[buffer(0)]], constant half *in [[buffer(1)]]) {
    thread half buf[64];
    for (int i = 0; i < 64; ++i) buf[i] = in[i];
    thread tensor<half, extents<int, 8, 8>, tensor_inline> tile(buf, extents<int, 8, 8>());
    tile[0, 0] = half(1.0h);
    out[0] = tile[0, 0];
}
