// Read-only lower-bound controls for the NVFP4 experts of a check.
// Row grouping matches today's thin kernels: THIN_ROWS=8 rows per 32-thread group.
#include <metal_stdlib>
using namespace metal;

constant uint H = 2304;
constant uint THIN_ROWS = 8;
constant uint ROW_GROUPS = H / THIN_ROWS;
constant uint MAX_VISITS = 44;
constant uint MAX_EXPERTS = 128;

struct ReadArgs { uint visit; uint distinct; };

// One distinct expert per grid row: 8 rows x (1152 code + 144 scale) bytes.
kernel void read_w13(device const uint *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                     device const uint *distinctIds [[buffer(2)]], device float *out [[buffer(3)]],
                     constant ReadArgs &a [[buffer(4)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint expert = distinctIds[a.visit * MAX_EXPERTS + group.y];
    ulong row = ulong(expert) * H + group.x * THIN_ROWS;
    device const uint4 *codes4 = (device const uint4 *)((device const uchar *)codes + row * 1152ul);
    device const uint4 *scales4 = (device const uint4 *)((device const uchar *)scales + row * 144ul);
    uint acc = 0;
    for (uint i = lane; i < THIN_ROWS * 72u; i += 32u) {
        uint4 v = codes4[i];
        acc += (v.x ^ v.y ^ v.z ^ v.w);
    }
    for (uint i = lane; i < THIN_ROWS * 9u; i += 32u) {
        uint4 v = scales4[i];
        acc += (v.x ^ v.y ^ v.z ^ v.w);
    }
    float total = simd_sum(float(acc));
    if (lane == 0) out[(a.visit * MAX_EXPERTS + expert) * ROW_GROUPS + group.x] = total;
}

// One distinct expert per grid row: 8 rows x (576 code + 72 scale) bytes.
kernel void read_w2(device const uint *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                    device const uint *distinctIds [[buffer(2)]], device float *out [[buffer(3)]],
                    constant ReadArgs &a [[buffer(4)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint expert = distinctIds[a.visit * MAX_EXPERTS + group.y];
    ulong row = ulong(expert) * H + group.x * THIN_ROWS;
    device const uint4 *codes4 = (device const uint4 *)((device const uchar *)codes + row * 576ul);
    device const uint2 *scales2 = (device const uint2 *)((device const uchar *)scales + row * 72ul);
    uint acc = 0;
    for (uint i = lane; i < THIN_ROWS * 36u; i += 32u) {
        uint4 v = codes4[i];
        acc += (v.x ^ v.y ^ v.z ^ v.w);
    }
    for (uint i = lane; i < THIN_ROWS * 9u; i += 32u) {
        uint2 v = scales2[i];
        acc += (v.x ^ v.y);
    }
    float total = simd_sum(float(acc));
    if (lane == 0) out[(a.visit * MAX_EXPERTS + expert) * ROW_GROUPS + group.x] = total;
}

// 64 MiB streaming warm load in its own command buffer.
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
