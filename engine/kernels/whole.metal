// Match the engine's one-token gemv. Each half SIMD group owns one row.
#include "common.h"

enum class Projection : uint { full = 0, rounded = 1, gate = 2 };
struct WindowArgs { uint cols; Projection output; uint packed; };
struct OutputArgs { uint cols, pos, packed; };
struct Row { uint target, base; };
struct Block { ushort4 a, b, c; };
struct Words { ushort4 value[4]; };

// Each code has the sign at bit zero and the magnitude above it. Move
// the sign back to bit 15 before adding the row's exponent offset.
inline ushort4 restore(ushort4 code, ushort base) {
    return rotate(code & ushort4(0xfff), ushort4(15)) + base;
}

inline Words decode(Block block, ushort base) {
    ushort4 d = (block.a >> 12) | ((block.b >> 8) & 0xf0) | ((block.c >> 4) & 0xf00);
    return {{restore(block.a, base), restore(block.b, base),
             restore(block.c, base), restore(d, base)}};
}

template <typename Args>
inline uint raw_start(uint row, constant Args &args) {
    return args.packed * (args.cols / 16) * 3 + (row - args.packed) * (args.cols / 4);
}

// Restore every input word for the offline check, including all raw rows.
kernel void restore_rows(device const ushort4 *w [[buffer(0)]],
                         device ushort4 *out [[buffer(1)]],
                         constant WindowArgs &args [[buffer(2)]],
                         device const Row *map [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    uint blocks = args.cols / 16, row = i / blocks, index = i % blocks;
    uint start = (map[row].target * blocks + index) * 4;
    if (row < args.packed) {
        Words v = decode(reinterpret_cast<device const Block *>(w)[i], ushort(map[row].base));
        UNROLL for (uint j = 0; j < 4; ++j) out[start + j] = v.value[j];
    } else {
        uint offset = raw_start(row, args) + index * 4;
        UNROLL for (uint j = 0; j < 4; ++j) out[start + j] = w[offset + j];
    }
}

// The mapped control has the same row permutation and original BF16
// data. Its only specialization is the absence of a compressed path.
template <bool Packed>
kernel void row_gemv(device const ushort4 *w [[buffer(0)]],
                     device const float4 *x [[buffer(1)]],
                     device float *y [[buffer(2)]],
                     constant WindowArgs &args [[buffer(3)]],
                     device const Row *map [[buffer(4)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_simdgroup]]) {
    uint lane = tid % 16, row = group * 2 + tid / 16;
    float s = 0;
    if (Packed && row < args.packed) {
        device const Block *blocks = reinterpret_cast<device const Block *>(w) + row * (args.cols / 16);
        ushort base = ushort(map[row].base);
        for (uint i = lane; i < args.cols / 16; i += 16) {
            Words v = decode(blocks[i], base);
            UNROLL for (uint j = 0; j < 4; j++) s = chain(s, x[i * 4 + j], widen(v.value[j]));
        }
    } else {
        uint offset = Packed ? raw_start(row, args) : row * (args.cols / 4);
        s = dense_chain(w + offset + lane * 4, x + lane * 4, args.cols);
    }
    threadgroup float part[32];
    part[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float total = 0;
        for (uint i = 0; i < 16; i++) total += part[tid + i];
        if (args.output == Projection::gate) y[map[row].target] = sigmoid(bf(total));
        else if (args.output == Projection::rounded) y[map[row].target] = bf(total);
        else y[map[row].target] = total;
    }
}

template [[host_name("mapped")]] kernel void row_gemv<false>(
    device const ushort4 *, device const float4 *, device float *, constant WindowArgs &, device const Row *, uint, uint);
template [[host_name("windowed")]] kernel void row_gemv<true>(
    device const ushort4 *, device const float4 *, device float *, constant WindowArgs &, device const Row *, uint, uint);

// The two rows share an input block. Each half of the SIMD group gates
// half the block, then swaps with its partner to restore the column order.
struct InputBlock { float4 value[4]; };

inline float4 gated(float4 x, float4 gate) {
    float4 v = x * gate;
    return float4(bf(v.x), bf(v.y), bf(v.z), bf(v.w));
}

template <bool Gated>
inline InputBlock wo_input(device const float4 *x, device const float4 *gate, uint k, uint tid) {
    if (!Gated) return {{x[k], x[k+1], x[k+2], x[k+3]}};
    bool upper = tid >= 16;
    uint i = k + (upper ? 2 : 0);
    float4 a = gated(x[i], gate[i]), b = gated(x[i+1], gate[i+1]);
    float4 c = simd_shuffle_xor(a, ushort(16)), d = simd_shuffle_xor(b, ushort(16));
    return {{upper ? c : a, upper ? d : b, upper ? a : c, upper ? b : d}};
}

// Packed rows come in pairs, so both halves always take the same branch.
template <bool Packed, bool Gated>
inline float wo_sum(device const ushort4 *data, device const float4 *x, device const float4 *gate,
                    constant OutputArgs &args, device const Row *map, uint row, uint tid) {
    uint lane = tid % 16;
    float s = 0;
    if (Packed && row < args.packed) {
        device const Block *blocks = reinterpret_cast<device const Block *>(data) + row * (args.cols / 16);
        ushort base = ushort(map[row].base);
        for (uint i = lane; i < args.cols / 16; i += 16) {
            InputBlock u = wo_input<Gated>(x, gate, i * 4, tid);
            Words v = decode(blocks[i], base);
            UNROLL for (uint j = 0; j < 4; j++) s = chain(s, u.value[j], widen(v.value[j]));
        }
    } else {
        uint offset = Packed ? raw_start(row, args) : row * (args.cols / 4);
        for (uint i = lane * 4; i < args.cols / 4; i += 64) {
            InputBlock u = wo_input<Gated>(x, gate, i, tid);
            UNROLL for (uint j = 0; j < 4; j++) s = chain(s, u.value[j], widen(data[offset + i + j]));
        }
    }
    return s;
}

inline void finish_wo(float sum, threadgroup float *part, device float *hist, device const ushort4 *taps,
                      device float *y, device const Row *map, uint pos, uint row, uint tid) {
    part[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid % 16 != 0) return;
    uint c = map[row].target;
    float total = 0;
    for (uint i = 0; i < 16; i++) total += part[tid + i];
    float now = bf(total);
    hist[(pos % PAST) * H + c] = now;
    float dot = conv4(widen(taps[c]), hist[((pos - 3) % PAST) * H + c],
                      hist[((pos - 2) % PAST) * H + c], hist[((pos - 1) % PAST) * H + c], now);
    y[c] = bf((dot + now) / sqrt(5.0f));
}

template <bool Packed>
kernel void wo_window(device const ushort4 *data [[buffer(0)]], device const float4 *x [[buffer(1)]],
                      device float *hist [[buffer(2)]], device const ushort4 *taps [[buffer(3)]],
                      device float *y [[buffer(4)]], constant OutputArgs &args [[buffer(5)]],
                      device const Row *map [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    uint row = group * 2 + tid / 16;
    float sum = wo_sum<Packed, false>(data, x, nullptr, args, map, row, tid);
    finish_wo(sum, part, hist, taps, y, map, args.pos, row, tid);
}

template [[host_name("mapped_wo")]] kernel void wo_window<false>(
    device const ushort4 *, device const float4 *, device float *, device const ushort4 *,
    device float *, constant OutputArgs &, device const Row *, uint, uint);
template [[host_name("windowed_wo")]] kernel void wo_window<true>(
    device const ushort4 *, device const float4 *, device float *, device const ushort4 *,
    device float *, constant OutputArgs &, device const Row *, uint, uint);

kernel void windowed_wo_gated(device const ushort4 *data [[buffer(0)]], device const float4 *x [[buffer(1)]],
                              device const float4 *gate [[buffer(2)]], device float *hist [[buffer(3)]],
                              device const ushort4 *taps [[buffer(4)]], device float *y [[buffer(5)]],
                              constant OutputArgs &args [[buffer(6)]], device const Row *map [[buffer(7)]],
                              uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    uint row = group * 2 + tid / 16;
    float sum = wo_sum<true, true>(data, x, gate, args, map, row, tid);
    finish_wo(sum, part, hist, taps, y, map, args.pos, row, tid);
}
