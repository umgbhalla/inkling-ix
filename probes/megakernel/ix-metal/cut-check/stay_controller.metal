
// Stay-alive controller stages of one bank visit, appended to the lab stream.metal copy.
// Four 768-thread groups, bounded grid barrier, sticky failed flag.
struct StayArgs { ResArgs m0, m1, m2; uint flags; uint spin; };
constant uint STAY_G = 4;

union StayShared {
    struct { MixScratch mix; float2 rows[H]; float2 part[8]; } msg;
    struct { SingleScratch single; float row[H]; float part[8]; } one;
};

inline bool stay_barrier(device atomic_uint *state, uint spin_limit, uint tid, threadgroup uint &keep) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        if (atomic_load_explicit(&state[2], memory_order_relaxed) != 0) {
            keep = 0;
        } else {
            uint my = atomic_load_explicit(&state[1], memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            uint old = atomic_fetch_add_explicit(&state[0], 1u, memory_order_relaxed);
            if (old == STAY_G - 1) {
                atomic_store_explicit(&state[0], 0u, memory_order_relaxed);
                if (atomic_load_explicit(&state[2], memory_order_relaxed) != 0) {
                    keep = 0;
                } else {
                    atomic_fetch_add_explicit(&state[3], 1u, memory_order_relaxed);
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    atomic_fetch_add_explicit(&state[1], 1u, memory_order_relaxed);
                    keep = 1;
                }
            } else {
                keep = 0;
                for (uint spins = 0; spins < spin_limit; spins++) {
                    if (atomic_load_explicit(&state[2], memory_order_relaxed) != 0) break;
                    if (atomic_load_explicit(&state[1], memory_order_relaxed) != my) {
                        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                        keep = 1;
                        break;
                    }
                }
                if (keep == 0 && atomic_load_explicit(&state[2], memory_order_relaxed) == 0) {
                    atomic_store_explicit(&state[2], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&state[4], 1u, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (keep == 0) return false;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return true;
}

kernel void stay_controller(device atomic_uint *state [[buffer(0)]],
                            device const float *R [[buffer(1)]],
                            device float *sBuf [[buffer(2)]],
                            device float *msg [[buffer(3)]],
                            device float *pair [[buffer(4)]],
                            device float *ctl [[buffer(5)]],
                            device float *mixed [[buffer(6)]],
                            device float *xi [[buffer(7)]],
                            device const float *Q0 [[buffer(8)]],
                            device const float *Q1 [[buffer(9)]],
                            device const float *Q2 [[buffer(10)]],
                            device const ushort4 *W0 [[buffer(11)]],
                            device const ushort4 *W1 [[buffer(12)]],
                            device const ushort4 *W2 [[buffer(13)]],
                            device const ushort *G0 [[buffer(14)]],
                            device const ushort *G1 [[buffer(15)]],
                            device const ushort *G2 [[buffer(16)]],
                            device const ushort *F0 [[buffer(17)]],
                            device const ushort *F1 [[buffer(18)]],
                            device const ushort *F2 [[buffer(19)]],
                            device const ushort *N0 [[buffer(20)]],
                            device const ushort *N1 [[buffer(21)]],
                            device const ushort *N2 [[buffer(22)]],
                            constant StayArgs &a [[buffer(23)]],
                            uint g [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup StayShared shared;
    threadgroup float2 pairPart[8];
    threadgroup float normPart[8];
    threadgroup float downPart[768];
    threadgroup uint keep = 0;
    if (tid == 0) {
        atomic_fetch_add_explicit(&state[5], 1u, memory_order_relaxed);
        keep = atomic_load_explicit(&state[2], memory_order_relaxed) == 0 ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (keep == 0) return;

    uint flags = a.flags; // bit 0 global, bit 1 local folded attention
    // Stage A: stream, main-bank and kv-bank residual mixes.
    if (g == 0) {
        if ((flags & 2u) != 0) {
            mix_single(R, Q0, a.m0, tid, sg, shared.one.single, shared.one.row);
            for (uint c = tid; c < H; c += 768) sBuf[c] = shared.one.row[c];
            float values[9];
            normalize_half(shared.one.row, shared.one.part, values, tid, sg);
            if (tid < 256) {
                UNROLL for (uint k = 0; k < 9; k++) {
                    uint c = tid + k * 256;
                    float v = bf(values[k]);
                    pair[c] = v;
                    pair[4 * H + c] = v;
                    pair[6 * H + c] = v;
                }
            }
        } else {
            mix_sources<false>(R, Q0, sBuf, a.m0, tid, sg, shared.msg.mix, nullptr);
        }
    } else if (g == 1) {
        mix_sources<true>(R, Q1, msg, a.m1, tid, sg, shared.msg.mix, shared.msg.rows);
        float2 values[9];
        normalize_half(shared.msg.rows, shared.msg.part, values, tid, sg);
        if (tid < 256) {
            UNROLL for (uint k = 0; k < 9; k++) {
                uint c = tid + k * 256;
                pair[H + c] = bf(values[k].x);
                pair[3 * H + c] = bf(values[k].y);
            }
        }
    } else if (g == 2) {
        if ((flags & 2u) != 0) {
            mix_sources<true>(R, Q2, msg + 2 * H, a.m2, tid, sg, shared.msg.mix, shared.msg.rows);
            float2 values[9];
            normalize_half(shared.msg.rows, shared.msg.part, values, tid, sg);
            if (tid < 256) {
                UNROLL for (uint k = 0; k < 9; k++) {
                    uint c = tid + k * 256;
                    pair[5 * H + c] = bf(values[k].x);
                    pair[7 * H + c] = bf(values[k].y);
                }
            }
        } else {
            mix_sources<false>(R, Q2, msg + 2 * H, a.m2, tid, sg, shared.msg.mix, nullptr);
        }
    }
    if (!stay_barrier(state, a.spin, tid, keep)) return;

    // Stage B: global visits pair_norm the three attention messages.
    if ((flags & 1u) != 0) {
        if (g < 3) {
            uint moff = g == 0 ? 0 : (g == 1 ? 2 * H : 3 * H);
            uint poff = g == 0 ? 0 : (g == 1 ? 4 * H : 6 * H);
            device const float *d = sBuf + g * H;
            device const float *m = msg + moff;
            device float *n = pair + poff;
            float dv[9], mv[9];
            float2 sum = 0;
            if (tid < 256) {
                #pragma clang fp contract(off)
                UNROLL for (uint k = 0; k < 9; k++) {
                    uint c = tid + k * 256;
                    float av = d[c], bv = m[c];
                    dv[k] = av;
                    mv[k] = bv;
                    sum += float2(av * av, bv * bv);
                }
                sum = simd_sum(sum);
                if (simd_is_first()) pairPart[sg] = sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 256) {
                float2 total = 0;
                for (uint i = 0; i < 8; i++) total += pairPart[i];
                float2 r = 1.0f / sqrt(total / H + EPS);
                UNROLL for (uint k = 0; k < 9; k++) {
                    uint c = tid + k * 256;
                    n[c] = bf(dv[k] * r.x);
                    n[H + c] = bf(mv[k] * r.y);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!stay_barrier(state, a.spin, tid, keep)) return;
    }

    // Stage C: three controller down projections (192 rows x 16 lanes = 4*768 threads).
    {
        uint rid = g * 48 + tid / 16;
        uint lane = tid % 16;
        uint m = rid / 64, row = rid % 64;
        device const ushort4 *W = m == 0 ? W0 : (m == 1 ? W1 : W2);
        uint poff = m == 0 ? 0 : (m == 1 ? 4 * H : 6 * H);
        uint coff = m == 0 ? 0 : (m == 1 ? 2 * 64 : 3 * 64);
        downPart[tid] = dense_chain(W + ulong(row) * (2 * H / 4) + lane * 4,
                                    (device const float4 *)(pair + poff) + lane * 4, 2 * H);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            float total = 0;
            uint base = tid;
            for (uint i = 0; i < 16; i++) total += downPart[base + i];
            ctl[coff + row] = bf(total);
        }
    }
    if (!stay_barrier(state, a.spin, tid, keep)) return;

    // Stage D: three controller up projections.
    {
        const uint NT = STAY_G * 768;
        for (uint q = g * 768 + tid; q < 3 * H; q += NT) {
            uint m = q / H, c = q % H;
            device const ushort *Ga = m == 0 ? G0 : (m == 1 ? G1 : G2);
            device const ushort *Fa = m == 0 ? F0 : (m == 1 ? F1 : F2);
            uint soff = ((flags & 2u) != 0) ? 0 : m * H;
            uint moff = m == 0 ? 0 : (m == 1 ? 2 * H : 3 * H);
            uint coff = m == 0 ? 0 : (m == 1 ? 2 * 64 : 3 * 64);
            device const float *d = sBuf + soff;
            device const float *mm = msg + moff;
            device const float *h = ctl + coff;
            float gg = 0, ff = 0;
            device const ushort4 *gp = (device const ushort4 *)(Ga + c * 64);
            device const ushort4 *fp = (device const ushort4 *)(Fa + c * 64);
            device const float4 *hp = (device const float4 *)h;
            #pragma clang loop unroll_count(8)
            for (uint j = 0; j < 16; j++) {
                float4 gv = widen(gp[j]), fv = widen(fp[j]), hv = hp[j];
                gg = fma(gv.x, hv.x, gg); ff = fma(fv.x, hv.x, ff);
                gg = fma(gv.y, hv.y, gg); ff = fma(fv.y, hv.y, ff);
                gg = fma(gv.z, hv.z, gg); ff = fma(fv.z, hv.z, ff);
                gg = fma(gv.w, hv.w, gg); ff = fma(fv.w, hv.w, ff);
            }
            mixed[moff + c] = fma(1.0f - tanh(ff), d[c], tanh(gg) * mm[c]);
        }
    }
    if (!stay_barrier(state, a.spin, tid, keep)) return;

    // Stage E: three attention input RMS norms into xi[0..2].
    if (g < 3) {
        uint i = g;
        uint moff = i == 0 ? 0 : (i == 1 ? 2 * H : 3 * H);
        device const float *x = mixed + moff;
        device const ushort *w = i == 0 ? N0 : (i == 1 ? N1 : N2);
        device float *y = xi + i * H;
        float xv[9], wv[9];
        float sum = 0;
        if (tid < 256) {
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 9; k++) {
                uint c = tid + k * 256;
                float v = x[c];
                xv[k] = v;
                wv[k] = widen(w[c]);
                sum = fma(v, v, sum);
            }
            sum = simd_sum(sum);
            if (simd_is_first()) normPart[sg] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            float total = 0;
            for (uint j = 0; j < 8; j++) total += normPart[j];
            float r = 1.0f / sqrt(total / H + EPS);
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 9; k++) {
                uint c = tid + k * 256;
                y[c] = bf(xv[k] * r * wv[k]);
            }
        }
    }
}
