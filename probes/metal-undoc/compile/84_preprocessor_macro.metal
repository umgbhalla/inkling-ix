#include <metal_stdlib>
using namespace metal;

kernel void k(device float *out [[buffer(0)]], constant float *in [[buffer(1)]]) {
#ifdef PROBE_MACRO
    out[0] = in[0] + PROBE_MACRO;
#else
    out[0] = in[0];
#endif
}
