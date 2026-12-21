// 5-bit certified output-head screen probe (block-32, fp16 scale, fp32 logits).
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(uint16_t b) {
  return as_type<float>(uint(b) << 16);
}

// Screen: decode low-bit row q_i and compute s_i = h.q_i, E_i = ||h||*rowerr_i.
kernel void head_screen(device const uchar* codes [[buffer(0)]],
                        device const ushort* scales [[buffer(1)]],
                        device const float* rowerr [[buffer(2)]],
                        device const float* h [[buffer(3)]],
                        device float* low [[buffer(4)]],
                        device float* high [[buffer(5)]],
                        constant uint& rows [[buffer(6)]],
                        constant uint& nb [[buffer(7)]],
                        constant float& hnorm [[buffer(8)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_position_in_threadgroup]]) {
  if (row >= rows) return;
  device const uchar* cp = codes + (ulong)row * nb * 20;
  device const ushort* sp = scales + (ulong)row * nb;
  float acc = 0.0f;
  for (uint b = 0; b < nb; ++b) {
    uint bitpos = lane * 5;
    uint byte = bitpos >> 3;
    uint sh = bitpos & 7;
    device const uchar* p = cp + (ulong)b * 20;
    uint16_t raw = uint16_t(p[byte]);
    if (byte + 1 < 20) raw |= uint16_t(p[byte + 1]) << 8;
    uint c5 = (uint(raw) >> sh) & 31u;
    int code = (c5 & 16u) ? int(c5) - 32 : int(c5);
    float sc = float(as_type<half>(sp[b]));
    acc += h[b * 32 + lane] * (float(code) * sc);
  }
  threadgroup float sm[32];
  sm[lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    float s = 0.0f;
    for (uint i = 0; i < 32; ++i) s += sm[i];
    float e = rowerr[row] * hnorm;
    low[row] = s - e;
    high[row] = s + e;
  }
}

// Reduce: lo = max(low), compact ids where high >= lo (inclusive tie rule).
kernel void head_reduce(device const float* low [[buffer(0)]],
                        device const float* high [[buffer(1)]],
                        device uint* ids [[buffer(2)]],
                        device uint* count [[buffer(3)]],
                        device float* lo_out [[buffer(4)]],
                        constant uint& rows [[buffer(5)]],
                        constant uint& cap [[buffer(6)]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
  threadgroup float smax[1024];
  float m = -INFINITY;
  for (uint i = tid; i < rows; i += nt) m = max(m, low[i]);
  smax[tid] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float x = -INFINITY;
    for (uint i = 0; i < nt; ++i) x = max(x, smax[i]);
    lo_out[0] = x;
    count[0] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float lo = lo_out[0];
  for (uint i = tid; i < rows; i += nt) {
    if (high[i] >= lo) {
      uint pos = atomic_fetch_add_explicit((device atomic_uint*)count, 1u, memory_order_relaxed);
      if (pos < cap) ids[pos] = i;
    }
  }
}

// Full-row bf16 head GEMV (baseline); 64 threads/row deterministic reduction.
kernel void head_baseline(device const ushort* W [[buffer(0)]],
                          device const float* h [[buffer(1)]],
                          device float* logits [[buffer(2)]],
                          constant uint& K [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]]) {
  device const ushort* wr = W + (ulong)row * K;
  float acc = 0.0f;
  for (uint k = lane; k < K; k += 64) acc += bf16_to_f32(wr[k]) * h[k];
  threadgroup float sm[64];
  sm[lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    float s = 0.0f;
    for (uint i = 0; i < 64; ++i) s += sm[i];
    logits[row] = s;
  }
}

// Gather: compute exact full-row logit for survivor ids, same order as baseline.
kernel void head_gather(device const ushort* W [[buffer(0)]],
                        device const float* h [[buffer(1)]],
                        device const uint* ids [[buffer(2)]],
                        device const uint* count [[buffer(3)]],
                        device float* candLogits [[buffer(4)]],
                        constant uint& K [[buffer(5)]],
                        uint gid [[threadgroup_position_in_grid]],
                        uint lane [[thread_position_in_threadgroup]]) {
  uint c = count[0];
  if (gid >= c) return;
  uint row = ids[gid];
  device const ushort* wr = W + (ulong)row * K;
  float acc = 0.0f;
  for (uint k = lane; k < K; k += 64) acc += bf16_to_f32(wr[k]) * h[k];
  threadgroup float sm[64];
  sm[lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    float s = 0.0f;
    for (uint i = 0; i < 64; ++i) s += sm[i];
    candLogits[gid] = s;
  }
}

// Same screen with 5-bit codes unpacked to one byte/weight (code+16);
// trades 490 MB table (vs 317 MB) for minimal decode instructions.
kernel void head_screen8(device const uchar* codes8 [[buffer(0)]],
                         device const ushort* scales [[buffer(1)]],
                         device const float* rowerr [[buffer(2)]],
                         device const float* h [[buffer(3)]],
                         device float* low [[buffer(4)]],
                         device float* high [[buffer(5)]],
                         constant uint& rows [[buffer(6)]],
                         constant uint& nb [[buffer(7)]],
                         constant float& hnorm [[buffer(8)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_position_in_threadgroup]]) {
  if (row >= rows) return;
  device const uchar* cp = codes8 + (ulong)row * nb * 32;
  device const ushort* sp = scales + (ulong)row * nb;
  float acc = 0.0f;
  for (uint b = 0; b < nb; ++b) {
    int code = int(cp[b * 32 + lane]) - 16;
    float sc = float(as_type<half>(sp[b]));
    acc += h[b * 32 + lane] * (float(code) * sc);
  }
  threadgroup float sm[32];
  sm[lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    float s = 0.0f;
    for (uint i = 0; i < 32; ++i) s += sm[i];
    float e = rowerr[row] * hnorm;
    low[row] = s - e;
    high[row] = s + e;
  }
}
