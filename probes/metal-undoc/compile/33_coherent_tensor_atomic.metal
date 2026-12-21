#include <metal_stdlib>
using namespace metal;

kernel void k(tensor<device coherent(device) half, dextents<int32_t, 2>> A,
             device coherent(device) atomic<float> *acc [[buffer(0)]],
             device half *out [[buffer(1)]]) {
    auto s = A.slice(0, 0);
    out[0] = s[0, 0];
    atomic_fetch_add_explicit(acc, 1.0f, memory_order_relaxed);
}
