// 5-bit certified output-head screen probe (block-32, fp16 scale, fp32 logits).
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(uint16_t b) {
  return as_type<float>(uint(b) << 16);
}

// Deterministic seeded uniform -> Gumbel noise shared by screen bounds, gather and full baseline.
inline float gumbel_noise(uint row, uint pos, uint seed) {
  uint x = row * 0x9e3779b9u ^ pos * 0x85ebca6bu ^ seed;
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  // strict (0,1): float rounding can map max to 1.0; clamp keeps Gumbel finite
  float u = clamp((float(x >> 8) + 0.5f) * (1.0f / 16777216.0f), 1.0e-7f, 0.9999999f);
  return -log(-log(u));
}

// Production head path: softcap 30*tanh(x/30), temperature division, then seeded Gumbel noise.
inline float final_score(float logit, uint row, uint pos, uint seed, float invT) {
  float c = 30.0f * metal::precise::tanh(logit * (1.0f / 30.0f));
  return c * invT + gumbel_noise(row, pos, seed);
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
    float e = nextafter(rowerr[row] * hnorm, INFINITY);
    low[row] = nextafter(s - e, -INFINITY);
    high[row] = nextafter(s + e, INFINITY);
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
    float e = nextafter(rowerr[row] * hnorm, INFINITY);
    low[row] = nextafter(s - e, -INFINITY);
    high[row] = nextafter(s + e, INFINITY);
  }
}

// Fast packed 5-bit screen: 4 lanes per 32-weight block; each lane decodes 8 consecutive
// 5-bit codes from 5 bytes (40 bits), so 32 lanes cover 8 blocks per step (nb % 8 == 0 for 2304).
kernel void head_screen5f(device const uchar* codes [[buffer(0)]],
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
  uint g = lane >> 2;          // block group 0..7
  uint c = lane & 3;           // chunk 0..3 (8 weights each)
  float acc = 0.0f;
  for (uint bg = 0; bg < nb; bg += 8) {
    uint b = bg + g;
    if (b < nb) {
      device const uchar* p = cp + (ulong)b * 20 + c * 5;
      uint64_t raw = uint64_t(p[0]) | (uint64_t(p[1]) << 8) | (uint64_t(p[2]) << 16) |
                     (uint64_t(p[3]) << 24) | (uint64_t(p[4]) << 32);
      float sc = float(as_type<half>(sp[b]));
      uint hbase = b * 32 + c * 8;
      #pragma unroll
      for (uint j = 0; j < 8; ++j) {
        uint c5 = uint(raw >> (j * 5)) & 31u;
        int code = (c5 & 16u) ? int(c5) - 32 : int(c5);
        acc += h[hbase + j] * (float(code) * sc);
      }
    }
  }
  threadgroup float sm[32];
  sm[lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    float s = 0.0f;
    for (uint i = 0; i < 32; ++i) s += sm[i];
    float e = nextafter(rowerr[row] * hnorm, INFINITY);
    low[row] = nextafter(s - e, -INFINITY);
    high[row] = nextafter(s + e, INFINITY);
  }
}

// Parallel two-stage reduce/compact: 128 threadgroups x 256 threads.
kernel void head_max_partial(device const float* low [[buffer(0)]],
                             device float* partial [[buffer(1)]],
                             device uint* count [[buffer(2)]],
                             constant uint& rows [[buffer(3)]],
                             device uint* fallback [[buffer(4)]],
                             uint gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint nt [[threads_per_threadgroup]],
                             uint ng [[threadgroups_per_grid]]) {
  threadgroup float sm[256];
  float m = -INFINITY;
  uint stride = ng * nt;
  for (uint i = gid * nt + tid; i < rows; i += stride) m = max(m, low[i]);
  sm[tid] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float x = -INFINITY;
    for (uint i = 0; i < nt; ++i) x = max(x, sm[i]);
    partial[gid] = x;
    if (gid == 0) { count[0] = 0; fallback[0] = 0; }
  }
}

kernel void head_compact(device const float* high [[buffer(0)]],
                         device const float* partial [[buffer(1)]],
                         device uint* ids [[buffer(2)]],
                         device uint* count [[buffer(3)]],
                         device float* lo_out [[buffer(4)]],
                         constant uint& rows [[buffer(5)]],
                         constant uint& cap [[buffer(6)]],
                         constant uint& ng [[buffer(7)]],
                         device const float* low8 [[buffer(8)]],
                         device uint* fallback [[buffer(9)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]]) {
  threadgroup float sm[256];
  float m = -INFINITY;
  for (uint i = tid; i < ng; i += nt) m = max(m, partial[i]);
  sm[tid] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float x = -INFINITY;
    for (uint i = 0; i < nt; ++i) x = max(x, sm[i]);
    lo_out[0] = x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float lo = lo_out[0];
  uint stride = ng * nt;
  for (uint i = gid * nt + tid; i < rows; i += stride) {
    float hv = high[i];
    float lv = low8[i];
    if (!isfinite(hv) || !isfinite(lv)) {
      atomic_store_explicit((device atomic_uint*)fallback, 1u, memory_order_relaxed);
      continue;
    }
    if (hv >= lo) {
      uint pos = atomic_fetch_add_explicit((device atomic_uint*)count, 1u, memory_order_relaxed);
      if (pos < cap) ids[pos] = i;
      else atomic_store_explicit((device atomic_uint*)fallback, 1u, memory_order_relaxed);
    }
  }
}


// Fast-packed 5-bit screen that outputs final-score bounds (softcap/temperature/Gumbel aware).
kernel void head_screen5f_final(device const uchar* codes [[buffer(0)]],
                                device const ushort* scales [[buffer(1)]],
                                device const float* rowerr [[buffer(2)]],
                                device const float* h [[buffer(3)]],
                                device float* low [[buffer(4)]],
                                device float* high [[buffer(5)]],
                                constant uint& rows [[buffer(6)]],
                                constant uint& nb [[buffer(7)]],
                                constant float& hnorm [[buffer(8)]],
                                constant uint& pos [[buffer(9)]],
                                constant uint& seed [[buffer(10)]],
                                constant float& invT [[buffer(11)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint lane [[thread_position_in_threadgroup]]) {
  if (row >= rows) return;
  device const uchar* cp = codes + (ulong)row * nb * 20;
  device const ushort* sp = scales + (ulong)row * nb;
  uint g = lane >> 2;
  uint c = lane & 3;
  float acc = 0.0f;
  for (uint bg = 0; bg < nb; bg += 8) {
    uint b = bg + g;
    if (b < nb) {
      device const uchar* p = cp + (ulong)b * 20 + c * 5;
      uint64_t raw = uint64_t(p[0]) | (uint64_t(p[1]) << 8) | (uint64_t(p[2]) << 16) |
                     (uint64_t(p[3]) << 24) | (uint64_t(p[4]) << 32);
      float sc = float(as_type<half>(sp[b]));
      uint hbase = b * 32 + c * 8;
      #pragma unroll
      for (uint j = 0; j < 8; ++j) {
        uint c5 = uint(raw >> (j * 5)) & 31u;
        int code = (c5 & 16u) ? int(c5) - 32 : int(c5);
        acc += h[hbase + j] * (float(code) * sc);
      }
    }
  }
  threadgroup float sm[32];
  sm[lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    float s = 0.0f;
    for (uint i = 0; i < 32; ++i) s += sm[i];
    float e = nextafter(rowerr[row] * hnorm, INFINITY);
    float lo = nextafter(s - e, -INFINITY);
    float hi = nextafter(s + e, INFINITY);
    float clo = 30.0f * metal::precise::tanh(lo * (1.0f / 30.0f));
    float chi = 30.0f * metal::precise::tanh(hi * (1.0f / 30.0f));
    if (clo > chi) { float tmp = clo; clo = chi; chi = tmp; }
    float noise = gumbel_noise(row, pos, seed);
    low[row] = clo * invT + noise;
    high[row] = chi * invT + noise;
  }
}

kernel void head_baseline_final(device const ushort* W [[buffer(0)]],
                                device const float* h [[buffer(1)]],
                                device float* scores [[buffer(2)]],
                                constant uint& K [[buffer(3)]],
                                constant uint& pos [[buffer(4)]],
                                constant uint& seed [[buffer(5)]],
                                constant float& invT [[buffer(6)]],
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
    scores[row] = final_score(s, row, pos, seed, invT);
  }
}

kernel void head_gather_final(device const ushort* W [[buffer(0)]],
                              device const float* h [[buffer(1)]],
                              device const uint* ids [[buffer(2)]],
                              device const uint* count [[buffer(3)]],
                              device float* candScores [[buffer(4)]],
                              constant uint& K [[buffer(5)]],
                              constant uint& pos [[buffer(6)]],
                              constant uint& seed [[buffer(7)]],
                              constant float& invT [[buffer(8)]],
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
    candScores[gid] = final_score(s, row, pos, seed, invT);
  }
}
