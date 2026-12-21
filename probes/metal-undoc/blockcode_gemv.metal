// Lossless bf16 block-code GEMV probe (M=1).
// Layout (confirmed in .comms/log.md, matches lean/spec/IxSpec/BlockCode.lean):
//   blocks of 64 weights along K; groups of 65536 blocks;
//   group data = u32 descriptors[gn] then payload bytes (no pad);
//   descriptor: top bits[7:0], w bits[11:8] (0..8), payload_offset/8 bits[31:12]
//     (offset relative to group payload start);
//   payload = 64 sign+mantissa bytes then 8*w bytes of consecutive w-bit
//     (top - exponent) fields, LSB-first;
//   group base u64 table separate.
#include <metal_stdlib>
using namespace metal;

inline float bf16_bits_to_float(uint16_t b) {
  return as_type<float>(uint(b) << 16);
}

inline uint16_t decode_weight(device const uchar* gd, uint gn, uint desc, uint lane) {
  uint top = desc & 0xffu;
  uint w = (desc >> 8) & 0xfu;
  uint off = (desc >> 12) * 8u;
  device const uchar* p = gd + (ulong)gn * 4 + off;
  uint8_t sm = p[lane];
  uint delta = 0;
  if (w > 0) {
    uint bitpos = lane * w;
    uint byte = bitpos >> 3;
    uint shift = bitpos & 7;
    uint16_t raw = uint16_t(p[64 + byte]);
    if (byte + 1 < 8 * w) raw |= uint16_t(p[64 + byte + 1]) << 8;
    delta = (uint(raw) >> shift) & ((1u << w) - 1u);
  }
  uint exp = top - delta;
  return uint16_t(((uint(sm) & 0x80u) << 8) | (exp << 7) | (uint(sm) & 0x7fu));
}

kernel void gemv_raw_bf16(device const uint16_t* W [[buffer(0)]],
                          device const uint16_t* x [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          constant uint& K [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]]) {
  device const uint16_t* wr = W + (ulong)row * K;
  float acc = 0.0f;
  uint k = lane;
  while (k < K) {
    acc += bf16_bits_to_float(wr[k]) * bf16_bits_to_float(x[k]);
    k += 64;
  }
  threadgroup float sm[64];
  sm[lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    float s = 0.0f;
    for (uint i = 0; i < 64; ++i) s += sm[i];
    y[row] = s;
  }
}

kernel void gemv_code_bf16(device const uchar* data [[buffer(0)]],
                           device const ulong* group_bases [[buffer(1)]],
                           device const uint16_t* x [[buffer(2)]],
                           device float* y [[buffer(3)]],
                           constant uint& nb [[buffer(4)]],
                           constant uint& total_blocks [[buffer(5)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_position_in_threadgroup]]) {
  float acc = 0.0f;
  uint base = row * nb;
  for (uint b = 0; b < nb; ++b) {
    uint block = base + b;
    uint g = block >> 16;
    uint local = block & 0xffffu;
    ulong gbase = group_bases[g];
    uint gn = min(65536u, total_blocks - (g << 16));
    device const uchar* gd = data + gbase;
    uint desc = *(device const uint32_t*)(gd + (ulong)local * 4);
    uint16_t bits = decode_weight(gd, gn, desc, lane);
    acc += bf16_bits_to_float(bits) * bf16_bits_to_float(x[b * 64 + lane]);
  }
  threadgroup float sm[64];
  sm[lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    float s = 0.0f;
    for (uint i = 0; i < 64; ++i) s += sm[i];
    y[row] = s;
  }
}

// Decode all blocks to raw uint16 for byte-exact codec verification.
kernel void unpack_bf16(device const uchar* data [[buffer(0)]],
                        device const ulong* group_bases [[buffer(1)]],
                        device uint16_t* out [[buffer(2)]],
                        constant uint& total_blocks [[buffer(3)]],
                        uint block [[threadgroup_position_in_grid]],
                        uint lane [[thread_position_in_threadgroup]]) {
  uint g = block >> 16;
  uint local = block & 0xffffu;
  ulong gbase = group_bases[g];
  uint gn = min(65536u, total_blocks - (g << 16));
  device const uchar* gd = data + gbase;
  uint desc = *(device const uint32_t*)(gd + (ulong)local * 4);
  out[(ulong)block * 64 + lane] = decode_weight(gd, gn, desc, lane);
}
