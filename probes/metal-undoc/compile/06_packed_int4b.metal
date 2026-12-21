#include <metal_stdlib>
using namespace metal;

kernel void k(device uchar *out [[buffer(0)]]) {
    packed_int4b<8> p;
    packed_uint4b<8> q;
    out[0] = p.as_storage_type()[0] + q.as_storage_type()[0];
}
