// Streaming warm-up load: reads 16 MiB per dispatch, used in its own command buffers
// before each measured round to bring the GPU clock up.
#include <metal_stdlib>
using namespace metal;

constant uint WARM_FLOAT4 = 64u * 1024u * 1024u / 16u;
kernel void warm_load(device const float4 *in [[buffer(0)]], device float *out [[buffer(1)]],
                      uint gid [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    float s = 0;
    for (uint i = gid; i < WARM_FLOAT4; i += n) {
        float4 v = in[i];
        s += v.x + v.y + v.z + v.w;
    }
    out[gid] = s;
}
