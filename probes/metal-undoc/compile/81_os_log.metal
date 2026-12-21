#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]], constant float *in [[buffer(1)]]) {
    metal::os_log_default.log("value %f", in[0]);
    out[0] = in[0];
}
