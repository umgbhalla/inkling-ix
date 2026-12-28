"""Make our disposable kernel copies from the post-fold worktree kernels.

Only build/kern/*.metal copies are changed. Adds:
- lanes.metal: lane_step_wo_conv (copy of lane_step multiplication + conv/history epilogue)
- dense.metal: gemm_step_wo_conv (copy of gemm_chains<16,8> + conv/history epilogue)
No engine sources are modified.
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
# Extra lab kernel used by the head-matrix variant.
head_matrix = pathlib.Path(__file__).resolve().parent / "head_matrix.metal"
if head_matrix.exists():
    shutil.copy2(head_matrix, out / head_matrix.name)

# ---- lanes.metal ----
p = out / "lanes.metal"
s = p.read_text()
s += r'''

// lane_step plus the static short conv and history store for the 2..8-token check.
// Buffers: 0 lane data, 1 attn, 2 slot 7 out, 3 args, 4 row map, 5 hist2, 6 taps.
struct LaneConvArgs { uint cols, packedRows, stride, tokens, pos; };
kernel void lane_step_wo_conv(device const ushort *data [[buffer(0)]],
                              device const float *x [[buffer(1)]],
                              device float *out [[buffer(2)]],
                              constant LaneConvArgs &a [[buffer(3)]],
                              device const LaneRow *rows [[buffer(4)]],
                              device float *hist [[buffer(5)]],
                              device const ushort4 *taps [[buffer(6)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint p [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * 16 + lane % 2 * 2 + lane / 8 % 2 * 4;
    ushort2 low = ushort2(rows[row].base, rows[row + 1].base);
    ushort2 high = ushort2(rows[row + 8].base, rows[row + 9].base);
    uint prefix = a.packedRows * (a.cols / 8);
    simdgroup_float8x8 partial[2] = {simdgroup_float8x8(0), simdgroup_float8x8(0)};
    for (uint k = p * 16; k < a.cols; k += 256) {
        uint index = (group * (a.cols / 16) + k / 16) * 32 + lane;
        Values v = weights(data, index, prefix, low, high);
        UNROLL for (uint halfK = 0; halfK < 2; halfK++) {
            simdgroup_float8x8 u;
            simdgroup_load(u, x + k + halfK * 8, a.stride);
            UNROLL for (uint i = 0; i < 2; i++) {
                simdgroup_bfloat8x8 w;
                reinterpret_cast<thread ushort2 &>(w) = v.w[2 * halfK + i];
                simdgroup_multiply_accumulate(partial[i], u, w, partial[i]);
            }
        }
    }
    threadgroup float2 sums[16][2][32];
    UNROLL for (uint i = 0; i < 2; i++) sums[p][i][lane] = mine(partial[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float woS[8][16];
    uint t = lane % 8 / 2 + lane / 16 * 4;
    if (p < 2) {
        float2 result = 0;
        UNROLL for (uint k = 0; k < 16; k++) result += sums[k][p][lane];
        result = float2(bf(result.x), bf(result.y));
        if (t < a.tokens) {
            uint local = lane % 2 * 2 + lane / 8 % 2 * 4 + p * 8;
            woS[t][local] = result.x;
            woS[t][local + 1] = result.y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint flat = p * 32 + lane;
    if (flat < a.tokens * 16) {
        uint tt = flat / 16, q = flat % 16;
        uint c = rows[group * 16 + q].target;
        float now = woS[tt][q];
        float p1 = 1 <= tt ? woS[tt - 1][q] : hist[((a.pos + tt - 1) % PAST) * H + c];
        float p2 = 2 <= tt ? woS[tt - 2][q] : hist[((a.pos + tt - 2) % PAST) * H + c];
        float p3 = 3 <= tt ? woS[tt - 3][q] : hist[((a.pos + tt - 3) % PAST) * H + c];
        float acc = conv4(widen(taps[c]), p3, p2, p1, now);
        out[tt * a.stride + c] = bf((acc + now) / sqrt(5.0f));
        hist[((a.pos + tt) % PAST) * H + c] = now;
    }
}
'''
p.write_text(s)

# ---- dense.metal ----
p = out / "dense.metal"
s = p.read_text()
s += r'''

// gemm_chains<16,8> for the output projection plus the static short conv and
// history store for the 2..8-token check. Buffers: 0 W, 1 attn, 2 slot 7 out,
// 3 args, 4 hist2, 5 taps.
struct GemmConvArgs { uint cols, round, stride, tokens, pos; };
kernel void gemm_step_wo_conv(device const bfloat *W [[buffer(0)]],
                              device const float *x [[buffer(1)]],
                              device float *out [[buffer(2)]],
                              constant GemmConvArgs &a [[buffer(3)]],
                              device float *hist [[buffer(4)]],
                              device const ushort4 *taps [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint p [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint R = 16, T = 8;
    device const bfloat *w = W + ulong(group.x) * R * a.cols;
    device const float *in = x + group.y * T * a.stride;
    simdgroup_float8x8 part[2][1];
    UNROLL for (uint i = 0; i < 2; i++) part[i][0] = simdgroup_float8x8(0);
    for (uint b = p * 16; b < a.cols; b += 256) UNROLL for (uint c = b; c < b + 16; c += 8) {
        simdgroup_float8x8 u[1];
        simdgroup_load(u[0], in + c, a.stride);
        UNROLL for (uint i = 0; i < 2; i++) {
            simdgroup_bfloat8x8 v;
            simdgroup_load(v, w + i * 8 * a.cols + c, a.cols, ulong2(0), true);
            simdgroup_multiply_accumulate(part[i][0], u[0], v, part[i][0]);
        }
    }
    threadgroup float2 sums[16][2][1][32];
    UNROLL for (uint i = 0; i < 2; i++) sums[p][i][0][lane] = mine(part[i][0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float woS[8][16];
    uint t = group.y * T + lane % 8 / 2 + lane / 16 * 4;
    if (p < 2) {
        float2 result = 0;
        UNROLL for (uint k = 0; k < 16; k++) result += sums[k][p][0][lane];
        if (a.round) result = float2(bf(result.x), bf(result.y));
        if (t < a.tokens) {
            uint local = p * 8 + lane % 2 * 2 + lane / 8 % 2 * 4;
            woS[t][local] = result.x;
            woS[t][local + 1] = result.y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint flat = p * 32 + lane;
    if (flat < a.tokens * 16) {
        uint tt = flat / 16, q = flat % 16;
        uint c = group.x * R + q;
        float now = woS[tt][q];
        float p1 = 1 <= tt ? woS[tt - 1][q] : hist[((a.pos + tt - 1) % PAST) * H + c];
        float p2 = 2 <= tt ? woS[tt - 2][q] : hist[((a.pos + tt - 2) % PAST) * H + c];
        float p3 = 3 <= tt ? woS[tt - 3][q] : hist[((a.pos + tt - 3) % PAST) * H + c];
        float acc = conv4(widen(taps[c]), p3, p2, p1, now);
        out[tt * a.stride + c] = bf((acc + now) / sqrt(5.0f));
        hist[((a.pos + tt) % PAST) * H + c] = now;
    }
}
'''
p.write_text(s)
