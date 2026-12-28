"""Make our disposable kernel copies from the stock engine kernels.

Only the generated build/kern/*.metal copies are changed; engine/kernels is untouched.
Adds:
- whole.metal: row_gemv round==2 writes sigmoid(bf(total)); windowed_wo_gated.
- moe.metal: expert_nvfp4_end (w2 + slot sum + conv/residual epilogue, NVFP4 one token).
"""
import pathlib
import shutil
import sys

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
for f in sorted(src.glob("*.metal")):
    shutil.copy2(f, out / f.name)

# ---- whole.metal ----
p = out / "whole.metal"
s = p.read_text()
old = '        y[map[row].target] = args.round ? bf(total) : total;'
new = '''        if (args.round == 2) y[map[row].target] = sigmoid(bf(total));
        else if (args.round == 1) y[map[row].target] = bf(total);
        else y[map[row].target] = total;'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
s += r'''

// Gated wo_window: sg holds sigmoid(bf(total)) from the late gate projection.
inline float4 gate_wo_x(float4 o, float4 g) {
    return float4(bf(o.x * g.x), bf(o.y * g.y), bf(o.z * g.z), bf(o.w * g.w));
}

template <bool Packed>
kernel void wo_window_gated(device const ushort4 *data [[buffer(0)]],
                            device const float4 *x [[buffer(1)]],
                            device const float4 *sg [[buffer(2)]],
                            device float *hist [[buffer(3)]],
                            device const ushort4 *taps [[buffer(4)]],
                            device float *y [[buffer(5)]],
                            constant WindowArgs &args [[buffer(6)]],
                            device const Row *map [[buffer(7)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_simdgroup]]) {
    uint lane = tid % 16, row = group * 2 + tid / 16;
    uint hh = tid / 16;
    threadgroup float part[32];
    float s = 0;
    // m.packed is even (Table.swift), so both rows of a group take the same branch.
    if (Packed && row < args.packed) {
        device const Block *blocks = reinterpret_cast<device const Block *>(data) + row * (args.cols / 16);
        ushort base = ushort(map[row].base);
        for (uint i = lane; i < args.cols / 16; i += 16) {
            uint k = i * 4 + hh * 2;
            float4 va = gate_wo_x(x[k], sg[k]);
            float4 vb = gate_wo_x(x[k + 1], sg[k + 1]);
            float4 oa = simd_shuffle_xor(va, ushort(16));
            float4 ob = simd_shuffle_xor(vb, ushort(16));
            float4 x0 = hh == 0 ? va : oa;
            float4 x1 = hh == 0 ? vb : ob;
            float4 x2 = hh == 0 ? oa : va;
            float4 x3 = hh == 0 ? ob : vb;
            Words v = decode(blocks[i], base);
            s = chain(s, x0, widen(v.value[0]));
            s = chain(s, x1, widen(v.value[1]));
            s = chain(s, x2, widen(v.value[2]));
            s = chain(s, x3, widen(v.value[3]));
        }
    } else {
        uint offset = Packed ? raw_start(row, args) : row * (args.cols / 4);
        device const ushort4 *w = data + offset + lane * 4;
        for (uint bb = 0; bb < args.cols / 4; bb += 64) {
            uint k = lane * 4 + bb + hh * 2;
            float4 va = gate_wo_x(x[k], sg[k]);
            float4 vb = gate_wo_x(x[k + 1], sg[k + 1]);
            float4 oa = simd_shuffle_xor(va, ushort(16));
            float4 ob = simd_shuffle_xor(vb, ushort(16));
            float4 x0 = hh == 0 ? va : oa;
            float4 x1 = hh == 0 ? vb : ob;
            float4 x2 = hh == 0 ? oa : va;
            float4 x3 = hh == 0 ? ob : vb;
            s = chain(s, x0, widen(w[bb + 0]));
            s = chain(s, x1, widen(w[bb + 1]));
            s = chain(s, x2, widen(w[bb + 2]));
            s = chain(s, x3, widen(w[bb + 3]));
        }
    }
    part[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint c = map[row].target;
        float total = 0;
        for (uint i = 0; i < 16; i++) total += part[tid + i];
        float now = bf(total);
        hist[(args.round % PAST) * H + c] = now;
        float4 t = widen(taps[c]);
        float dot = conv4(t, hist[((args.round - 3) % PAST) * H + c],
                          hist[((args.round - 2) % PAST) * H + c],
                          hist[((args.round - 1) % PAST) * H + c], now);
        y[c] = bf((dot + now) / sqrt(5.0f));
    }
}
template [[host_name("windowed_wo_gated")]] kernel void wo_window_gated<true>(
    device const ushort4 *, device const float4 *, device const float4 *, device float *,
    device const ushort4 *, device float *, constant WindowArgs &, device const Row *, uint, uint);
'''
p.write_text(s)

# ---- moe.metal ----
p = out / "moe.metal"
s = p.read_text()
s += r'''

// One-token NVFP4 w2 + slot sum + short conv/residual epilogue.
// 576 groups x 256 threads: SIMD group k is slot k, its 32 lanes keep today's 4 rows.
kernel void expert_nvfp4_end(device const uint *codes [[buffer(0)]],
                             device const uchar *scales [[buffer(1)]],
                             device const float *amax [[buffer(2)]],
                             device const float *denom [[buffer(3)]],
                             device const uint *ids [[buffer(4)]],
                             device const float4 *x [[buffer(5)]],
                             device const float *fp8 [[buffer(6)]],
                             device float *hist [[buffer(7)]],
                             device const ushort4 *convw [[buffer(8)]],
                             device const float *P [[buffer(9)]],
                             device const float *A [[buffer(10)]],
                             device float *next [[buffer(11)]],
                             device float *moe [[buffer(12)]],
                             device float *F [[buffer(13)]],
                             constant uint4 &a [[buffer(14)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint r = lane / 8, ch = lane % 8;
    uint cols = a.x, words = cols / 8;
    uint e = ids[sg];
    ulong row = ulong(e) * H + group * 4 + r;
    float outer = amax[e] / denom[0], sum = 0;
    device const uint *w = codes + row * words;
    device const uchar *sc = scales + row * (words / 2);
    device const float4 *in = x + (a.y != 0 ? sg * (cols / 4) : 0);
    #pragma clang loop unroll_count(6)
    for (uint i = ch; i < words; i += 8) {
        uint c = w[i];
        float scale = fp8[sc[i / 2]] * outer;
        float2 v0 = e2m1_pair(c), v1 = e2m1_pair(c >> 4), v2 = e2m1_pair(c >> 8), v3 = e2m1_pair(c >> 12);
        sum = chain(sum, in[i * 2], float4(v0.x, v1.x, v2.x, v3.x) * scale);
        sum = chain(sum, in[i * 2 + 1], float4(v0.y, v1.y, v2.y, v3.y) * scale);
    }
    threadgroup float part[8][32];
    part[sg][lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint rr = lane / 8, slot = lane % 8;
        float value = 0;
        for (uint i = 0; i < 8; i++) value += part[slot][rr * 8 + i];
        value = bf(value);
        float now = 0;
        for (uint k = 0; k < 8; k++) now += simd_shuffle(value, ushort(rr * 8 + k));
        if (slot == 0) {
            uint c = group * 4 + rr;
            moe[c] = now;
            hist[(a.z % PAST) * H + c] = now;
            float4 t = widen(convw[c]);
            float acc = conv4(t, hist[((a.z - 3) % PAST) * H + c],
                              hist[((a.z - 2) % PAST) * H + c],
                              hist[((a.z - 1) % PAST) * H + c], now);
            float f = bf((acc + now) / sqrt(5.0f));
            F[c] = f;
            next[c] = a.w != 0 ? bf(A[c] + f) : bf(P[c] + A[c] + f);
        }
    }
}
'''
p.write_text(s)
