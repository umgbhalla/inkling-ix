#include "common.h"

// L17 [S]. The intermediate stays float4 until the original BF16 conversion.
kernel void apply_gate(device float4 *out [[buffer(0)]],
                       device const float4 *gate [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    float4 o = out[i], g = gate[i];
    out[i] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                    bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}
