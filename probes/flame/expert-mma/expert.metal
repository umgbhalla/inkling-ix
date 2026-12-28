// Appended to a temporary copy of moe.metal. Each row uses the existing
// float scratch. The first half holds raw half codes, then the block scales.
kernel void lab_mx(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                   constant uint2 &a [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint i = g.x * 128 + sg * 32 + lane, col = i % a.y;
    float v = x[g.y * a.x + i];
    int k = mx_exponent(simd_max(abs(v)));
    device float *row = y + g.y * a.x + i - col;
    reinterpret_cast<device half *>(row)[col] = half(e4m3(ldexp(v, -k)));
    if (!lane) row[a.y / 2 + col / 32] = float(k);
}

inline thread half2 &pair16(thread simdgroup_half8x8 &m) {
    return reinterpret_cast<thread half2 &>(m);
}

// For signed E4M3, 512*x = 512*hi + lo. Every limb dot has magnitude
// below 2^24. Combine the four exact integers before rounding to float.
inline long2 join_limbs(float2 hh, float2 hl, float2 lh, float2 ll) {
    return (long2(hh) * 512L + long2(hl) + long2(lh)) * 512L + long2(ll);
}

template<bool NV, bool GRID, bool PLAIN>
kernel void expert_lab(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                       device const float *amax [[buffer(2)]], device const float *denom [[buffer(3)]],
                       device const uint *plan [[buffer(4)]], device const float *x [[buffer(5)]],
                       device float *y [[buffer(6)]], constant TileArgs &a [[buffer(7)]],
                       device const float *fp8 [[buffer(8)]], uint2 g [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint B = NV ? 16 : 32;
    // The lane owns two adjacent columns of one row of an 8x8 matrix.
    uint r = lane % 8 / 2 + lane / 16 * 4, k = lane % 2 * 2 + lane / 8 % 2 * 4;
    uint first = g.x * 8 + r, slot = first / H, e, count;
    uint2 items;
    if (PLAIN) {
        e = plan[slot];
        count = 1;
        items = uint2(slot);
    } else {
        device const Tile &tile = reinterpret_cast<device const Tile *>(plan)[g.y];
        e = tile.expert;
        count = tile.count;
        items = uint2(tile.item[k], tile.item[k+1]);
    }
    uint blocks = a.cols / B;
    ulong row = ulong(e) * H + first % H;
    device const uchar *w = codes + row * (NV ? a.cols / 2 : a.cols);
    device const uchar *s = scales + row * blocks;
    uint2 offs = items / 8 * a.stride + (a.perSlot ? items % 8 * a.cols : uint2(0));
    device const half *x0 = reinterpret_cast<device const half *>(x + offs.x);
    device const half *x1 = reinterpret_cast<device const half *>(x + offs.y);
    device const float *sx = x + a.cols / 2;
    float2 sum = 0;
    long2 exact = 0;
    for (uint b = 0; b < blocks; ++b) {
        simdgroup_float8x8 dot = simdgroup_float8x8(0), hl, lh, ll;
        if (!NV && GRID) {
            hl = simdgroup_float8x8(0);
            lh = simdgroup_float8x8(0);
            ll = simdgroup_float8x8(0);
        }
        UNROLL for (uint j = 0; j < B; j += 8) {
            uint c = b * B + j;
            half2 u = half2(x0[c + r], x1[c + r]), v;
            if (NV) {
                uint packed = w[(c + k) / 2];
                v = half2(e2m1_pair(packed | (packed << 12)) * 2.0f);
            } else {
                v = half2(fp8[w[c+k]], fp8[w[c+k+1]]);
            }
            simdgroup_half8x8 left, right;
            if (!NV && GRID) {
                simdgroup_half8x8 loV, loU;
                pair16(left) = trunc(v);
                pair16(right) = trunc(u);
                pair16(loV) = (v - pair16(left)) * 512.0h;
                pair16(loU) = (u - pair16(right)) * 512.0h;
                simdgroup_multiply_accumulate(hl, left, loU, hl);
                simdgroup_multiply_accumulate(lh, loV, right, lh);
                simdgroup_multiply_accumulate(ll, loV, loU, ll);
            } else {
                pair16(left) = v;
                pair16(right) = u;
            }
            simdgroup_multiply_accumulate(dot, left, right, dot);
        }
        float2 scale = float2(sx[offs.x + b], sx[offs.y + b]);
        if (NV) {
            float2 term = mine(dot) * (scale * (0.25f * fp8[s[b]]));
            // block_isF32 makes the conversion to the integer grid exact.
            if (GRID) exact += long2(term * 0x1p20f);
            else sum += term;
        } else {
            float2 d = GRID ? float2(join_limbs(mine(dot), mine(hl), mine(lh), mine(ll))) * 0x1p-18f : mine(dot);
            // Match the stock exponent-byte interpretation for a zero scale.
            if (s[b]) sum += ldexp(d, int2(scale) + int(s[b]) - 127);
        }
    }
    if (NV) {
        if (GRID) sum = float2(exact) * 0x1p-20f;
        sum *= float2(sx[offs.x + blocks], sx[offs.y + blocks]);
        sum *= amax[e] / denom[0];
    }
    UNROLL for (uint i = 0; i < 2; ++i) {
        uint item = items[i];
        if (k+i < count) y[item / 8 * a.stride + item % 8 * H + first % H] = bf(sum[i]);
    }
}

#define LAB(NAME,NV,GRID,PLAIN) template [[host_name(NAME)]] kernel void expert_lab<NV,GRID,PLAIN>( \
    device const uchar *, device const uchar *, device const float *, device const float *, device const uint *, \
    device const float *, device float *, constant TileArgs &, device const float *, uint2, uint);
LAB("nva_one", true, false, true)
LAB("nva_tile", true, false, false)
LAB("nvb_one", true, true, true)
LAB("nvb_tile", true, true, false)
LAB("mxa_one", false, false, true)
LAB("mxa_tile", false, false, false)
LAB("mxb_one", false, true, true)
LAB("mxb_tile", false, true, false)
