// Certified 5-bit output head for engine/: GPU-only outward hnorm, fast-packed 5f screen,
// parallel reduce/compact, indirect gather, guarded full-head fallback, and pick.
// Table layout: 72 blocks/row of 32 weights: 20 B packed 5-bit (code+16? no: two's complement 5-bit,
// LSB-first) + 2 B fp16 scale; descriptorless sequential rows. Row error includes conservative
// gamma_D margin and is rounded up. Engine keeps all buffers in/out unchanged: substitutes for
// gemv("unembed") + argmax_part + argmax_final; writes token[0] and generated[pos].
#include "common.h"

struct HeadScreenArgs { uint rows, nb; };
struct HeadReduceArgs { uint rows; };
struct HeadCompactArgs { uint rows, cap, ng; };
struct HeadGatherArgs { uint cols; };
struct HeadFallbackArgs { uint cols, cap; };
struct HeadPickArgs { uint rows, cap; };

// GPU-only outward upper bound for ||y||_2: float32 sum of squares plus 2e-4 relative margin
// (n*u = 2304*2^-24 = 1.37e-4 < 2e-4 covers multiply/sum rounding; nextafter covers sqrt/f32).
// Very small squared norms can lose terms to flushing. Below 2^-96 the
// relative margin alone need not cover that error. Use the full head there.
kernel void head_hnorm(device const float *y [[buffer(0)]],
                       device float *hnorm [[buffer(1)]],
                       device uint *ctrl [[buffer(2)]],
                       uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float part[256];
    float s = 0.0f;
    for (uint k = tid; k < H; k += 256) {
        float v = y[k];
        s += v * v;
    }
    part[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 256; ++i) total += part[i];
        float r = sqrt(total * (1.0f + 2.0e-4f));
        if (!isfinite(r) || total < 0x1p-96f) { hnorm[0] = INFINITY; ctrl[4] = 1; }
        else {
            uint bits = as_type<uint>(r);
            hnorm[0] = as_type<float>(bits + 1u);  // outward f32 ulp
            ctrl[4] = 0;
        }
    }
}

inline void head_interval(float s, float error, float norm, device float *low, device float *high, uint row) {
    // The table includes the relative dot error. Cover the absolute term
    // for flushed sums and products in both dots too (SumError.lean).
    float e = nextafter(fma(error, norm, 0x1p-112f), INFINITY);
    low[row] = nextafter(s - e, -INFINITY);
    high[row] = nextafter(s + e, INFINITY);
}

// Fast-packed 5-bit screen: 4 lanes per 32-weight block, 8 consecutive 5-bit codes/lane.
kernel void head_screen5f(device const uchar *codes [[buffer(0)]],
                          device const ushort *scales [[buffer(1)]],
                          device const float *rowerr [[buffer(2)]],
                          device const float *y [[buffer(3)]],
                          device const float *hnorm [[buffer(4)]],
                          device float *low [[buffer(5)]],
                          device float *high [[buffer(6)]],
                          constant HeadScreenArgs &a [[buffer(7)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]]) {
    if (row >= a.rows) return;
    device const uchar *cp = codes + ulong(row) * a.nb * 20;
    device const ushort *sp = scales + ulong(row) * a.nb;
    uint g = lane >> 2;
    uint c = lane & 3;
    float acc = 0.0f;
    for (uint bg = 0; bg < a.nb; bg += 8) {
        uint b = bg + g;
        if (b < a.nb) {
            device const uchar *p = cp + ulong(b) * 20 + c * 5;
            uint64_t raw = uint64_t(p[0]) | (uint64_t(p[1]) << 8) | (uint64_t(p[2]) << 16) |
                           (uint64_t(p[3]) << 24) | (uint64_t(p[4]) << 32);
            float sc = float(as_type<half>(sp[b]));
            uint hbase = b * 32 + c * 8;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                uint c5 = uint(raw >> (j * 5)) & 31u;
                int code = (c5 & 16u) ? int(c5) - 32 : int(c5);
                acc += y[hbase + j] * (float(code) * sc);
            }
        }
    }
    threadgroup float sm[32];
    sm[lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float s = 0.0f;
        for (uint i = 0; i < 32; ++i) s += sm[i];
        head_interval(s, rowerr[row], hnorm[0], low, high, row);
    }
}

// (O1) Reuse a decoded row across N consecutive output heads. The packed
// block has five aligned words. Lane c needs bytes [5*c, 5*c+5), which
// start c bytes into word c and always end within the next word.
struct HeadBatchArgs { uint rows, nb, stride; };
template <uint N>
kernel void head_screen_batch(device const uint *codes [[buffer(0)]],
                              device const ushort *scales [[buffer(1)]],
                              device const float *rowerr [[buffer(2)]],
                              device const float *y [[buffer(3)]],
                              device const float *hnorm [[buffer(4)]],
                              device float *low [[buffer(5)]],
                              device float *high [[buffer(6)]],
                              constant HeadBatchArgs &a [[buffer(7)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_position_in_threadgroup]]) {
    if (row >= a.rows) return;
    uint c = lane % 4;
    float acc[N] = {};
    for (uint b = lane / 4; b < a.nb; b += 8) {
        ulong block = ulong(row) * a.nb + b;
        device const uint *p = codes + block * 5 + c;
        ulong raw = (ulong(p[0]) | (ulong(p[1]) << 32)) >> (8 * c);
        float scale = float(as_type<half>(scales[block]));
        float w[8];
        UNROLL for (uint j = 0; j < 8; j++) {
            uint bits = uint(raw >> (j * 5)) & 31;
            w[j] = float((bits & 16) ? int(bits) - 32 : int(bits)) * scale;
        }
        UNROLL for (uint t = 0; t < N; t++) {
            device const float4 *x = (device const float4 *)(y + t * a.stride + b * 32 + c * 8);
            UNROLL for (uint j = 0; j < 2; j++) {
                float4 v = x[j];
                UNROLL for (uint i = 0; i < 4; i++) acc[t] += v[i] * w[j * 4 + i];
            }
        }
    }

    threadgroup float partial[N][32];
    UNROLL for (uint t = 0; t < N; t++) partial[t][lane] = acc[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < N) {
        float s = 0;
        for (uint i = 0; i < 32; i++) s += partial[lane][i];
        head_interval(s, rowerr[row], hnorm[lane], low, high, lane * a.rows + row);
    }
}

template [[host_name("head_screen_x2")]] kernel void head_screen_batch<2>(
    device const uint *, device const ushort *, device const float *, device const float *, device const float *,
    device float *, device float *, constant HeadBatchArgs &, uint, uint);
template [[host_name("head_screen_x3")]] kernel void head_screen_batch<3>(
    device const uint *, device const ushort *, device const float *, device const float *, device const float *,
    device float *, device float *, constant HeadBatchArgs &, uint, uint);
template [[host_name("head_screen_x4")]] kernel void head_screen_batch<4>(
    device const uint *, device const ushort *, device const float *, device const float *, device const float *,
    device float *, device float *, constant HeadBatchArgs &, uint, uint);
template [[host_name("head_screen_x8")]] kernel void head_screen_batch<8>(
    device const uint *, device const ushort *, device const float *, device const float *, device const float *,
    device float *, device float *, constant HeadBatchArgs &, uint, uint);

// Matrix-form 5-bit screen for checks of 4 to 8 tokens. Decode the fast-packed
// table into a shared K32x8 float tile and score it with float 8x8 simdgroup
// products. A threadgroup has 512 threads (16 SIMD groups) and covers 128 rows.
struct HeadMatrixArgs { uint rows, nb, yStride, tokens; };
kernel void head_screen_matrix(device const uchar *codes [[buffer(0)]],
                               device const ushort *scales [[buffer(1)]],
                               device const float *rowerr [[buffer(2)]],
                               device const float *y [[buffer(3)]],
                               device const float *hnorm [[buffer(4)]],
                               device float *low [[buffer(5)]],
                               device float *high [[buffer(6)]],
                               constant HeadMatrixArgs &a [[buffer(7)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tile[16][32][8];
    uint base = group * 128 + sg * 8;
    uint rl = lane / 4;
    uint chunk = lane % 4;
    uint row = base + rl;
    bool valid = row < a.rows;
    device const uchar *cp = valid ? codes + ulong(row) * a.nb * 20 : codes;
    device const ushort *sp = valid ? scales + ulong(row) * a.nb : scales;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint b = 0; b < a.nb; b++) {
        uint64_t raw = 0;
        if (valid) {
            device const uchar *q = cp + ulong(b) * 20 + chunk * 5;
            raw = uint64_t(q[0]) | (uint64_t(q[1]) << 8) | (uint64_t(q[2]) << 16) |
                  (uint64_t(q[3]) << 24) | (uint64_t(q[4]) << 32);
        }
        float sc = valid ? float(as_type<half>(sp[b])) : 0.0f;
        UNROLL for (uint j = 0; j < 8; j++) {
            uint c5 = uint(raw >> (j * 5)) & 31u;
            int code = (c5 & 16u) ? int(c5) - 32 : int(c5);
            tile[sg][chunk * 8 + j][rl] = valid ? float(code) * sc : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint j = 0; j < 4; j++) {
            simdgroup_float8x8 A, B;
            simdgroup_load(A, y + b * 32u + j * 8u, a.yStride);
            simdgroup_load(B, &tile[sg][j * 8][0], 8);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    float2 s = mine(C);
    uint t = lane % 8 / 2 + lane / 16 * 4;
    uint col = lane % 2 * 2 + lane / 8 % 2 * 4;
    if (t < a.tokens) {
        uint r0 = base + col;
        if (r0 < a.rows)
            head_interval(s.x, rowerr[r0], hnorm[t], low, high, t * a.rows + r0);
        if (r0 + 1 < a.rows)
            head_interval(s.y, rowerr[r0 + 1], hnorm[t], low, high, t * a.rows + r0 + 1);
    }
}

// Parallel max over low (also resets ctrl[0]=count and ctrl[3]=fallback; keeps ctrl[4]=hbad).
kernel void head_reduce_max(device const float *low [[buffer(0)]],
                            device float *partial [[buffer(1)]],
                            device uint *ctrl [[buffer(2)]],
                            device uint *fargs [[buffer(3)]],
                            constant HeadReduceArgs &a [[buffer(4)]],
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint nt [[threads_per_threadgroup]],
                            uint ng [[threadgroups_per_grid]]) {
    threadgroup float sm[256];
    float m = -INFINITY;
    uint stride = ng * nt;
    for (uint i = gid * nt + tid; i < a.rows; i += stride) m = max(m, low[i]);
    sm[tid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float x = -INFINITY;
        for (uint i = 0; i < nt; ++i) x = max(x, sm[i]);
        partial[gid] = x;
        if (gid == 0) { ctrl[0] = 0; ctrl[3] = 0; fargs[0] = 0; }
    }
}

kernel void head_compact(device const float *high [[buffer(0)]],
                         device const float *partial [[buffer(1)]],
                         device uint *ids [[buffer(2)]],
                         device uint *ctrl [[buffer(3)]],
                         device const float *low [[buffer(4)]],
                         device uint *fargs [[buffer(5)]],
                         constant HeadCompactArgs &a [[buffer(6)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]]) {
    threadgroup float sm[256];
    if (ctrl[4] != 0) {
        if (gid == 0 && tid == 0) fargs[0] = a.rows;
        return;
    }
    float m = -INFINITY;
    for (uint i = tid; i < a.ng; i += nt) m = max(m, partial[i]);
    sm[tid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float x = -INFINITY;
        for (uint i = 0; i < nt; ++i) x = max(x, sm[i]);
        sm[0] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lo = sm[0];
    uint stride = a.ng * nt;
    for (uint i = gid * nt + tid; i < a.rows; i += stride) {
        float hv = high[i];
        float lv = low[i];
        if (!isfinite(hv) || !isfinite(lv)) {
            atomic_store_explicit((device atomic_uint *)&ctrl[3], 1u, memory_order_relaxed);
            atomic_store_explicit((device atomic_uint *)fargs, a.rows, memory_order_relaxed);
            continue;
        }
        if (hv >= lo) {
            uint pos = atomic_fetch_add_explicit((device atomic_uint *)&ctrl[0], 1u, memory_order_relaxed);
            if (pos < a.cap) ids[pos] = i;
            else if (pos == a.cap) {
                atomic_store_explicit((device atomic_uint *)&ctrl[3], 1u, memory_order_relaxed);
                atomic_store_explicit((device atomic_uint *)fargs, a.rows, memory_order_relaxed);
            }
        }
    }
}

// Same chains and final fold as gemv, without a BF16 round. Two rows share
// a SIMD group. Every lane reaches the barrier, including an odd last row.
inline float head_dot(device const ushort4 *W, device const float4 *y, uint row,
                      uint cols, uint tid, threadgroup float *part) {
    uint lane = tid % 16;
    part[tid] = dense_chain(W + ulong(row) * (cols / 4) + lane * 4, y + lane * 4, cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    if (lane == 0) {
        for (uint i = 0; i < 16; i++) s += part[tid + i];
    }
    return s;
}

kernel void head_gather(device const ushort4 *W [[buffer(0)]],
                        device const float4 *y [[buffer(1)]],
                        device const uint *ids [[buffer(2)]],
                        device const uint *ctrl [[buffer(3)]],
                        device float *cand [[buffer(4)]],
                        constant HeadGatherArgs &a [[buffer(5)]],
                        uint gid [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]]) {
    // The indirect grid still counts individual rows. On overflow that count
    // exceeds the allocated ids and candidates. Only the fallback may run.
    uint n = ctrl[0];
    if (ctrl[3] || ctrl[4] || 2 * gid >= n) return;
    uint i = 2 * gid + tid / 16;
    threadgroup float part[32];
    float s = head_dot(W, y, ids[min(i, n - 1)], a.cols, tid, part);
    if (tid % 16 == 0 && i < n) cand[i] = s;
}

kernel void head_full_fallback(device const ushort4 *W [[buffer(0)]],
                               device const float4 *y [[buffer(1)]],
                               device float *logits [[buffer(2)]],
                               device const uint *ctrl [[buffer(3)]],
                               constant HeadFallbackArgs &a [[buffer(4)]],
                               uint gid [[threadgroup_position_in_grid]],
                               uint rows [[threadgroups_per_grid]],
                               uint tid [[thread_position_in_threadgroup]]) {
    uint n = ctrl[0];
    if (ctrl[3] == 0 && ctrl[4] == 0 && n > 0 && n <= a.cap) return;
    if (2 * gid >= rows) return;
    uint row = 2 * gid + tid / 16;
    threadgroup float part[32];
    float s = head_dot(W, y, min(row, rows - 1), a.cols, tid, part);
    if (tid % 16 == 0 && row < rows) logits[row] = s;
}

// Pick token from candidates (normal path) or full logits (fallback); ties -> lower id.
kernel void head_pick(device const float *cand [[buffer(0)]],
                      device const uint *ids [[buffer(1)]],
                      device const float *logits [[buffer(2)]],
                      device const uint *ctrl [[buffer(3)]],
                      device uint *token [[buffer(4)]],
                      device uint *generated [[buffer(5)]],
                      constant HeadPickArgs &a [[buffer(6)]],
                      uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float bv[256];
    threadgroup uint bi[256];
    uint n = ctrl[0];
    bool fb = ctrl[3] != 0 || ctrl[4] != 0 || n == 0 || n > a.cap;
    float best = -INFINITY;
    uint id = 0xFFFFFFFF;
    if (!fb) {
        for (uint j = tid; j < n; j += 256) {
            float v = cand[j];
            uint i = ids[j];
            if (v > best || (v == best && i < id)) { best = v; id = i; }
        }
    } else {
        for (uint i = tid; i < a.rows; i += 256) {
            float v = logits[i];
            if (v > best || (v == best && i < id)) { best = v; id = i; }
        }
    }
    bv[tid] = best;
    bi[tid] = id;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float b = bv[0];
        uint w = bi[0];
        for (uint i = 1; i < 256; ++i) {
            float v = bv[i];
            uint j = bi[i];
            if (v > b || (v == b && j < w)) { b = v; w = j; }
        }
        token[0] = w;
        generated[0] = w;
    }
}
