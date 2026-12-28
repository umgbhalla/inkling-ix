// The short check has at most eight tokens, each with eight distinct picks.
// One thread owns each expert. A set bit names the token * 8 + slot.
inline uint matches(uint4 a, uint4 b, uint e) {
    uint4 flags = select(uint4(0), uint4(1,2,4,8), a == e)
                | select(uint4(0), uint4(16,32,64,128), b == e);
    return flags.x | flags.y | flags.z | flags.w;
}

inline uint take_item(thread uint2 &mask) {
    bool low = mask.x != 0;
    uint bits = low ? mask.x : mask.y;
    uint item = (low ? 0u : 32u) + ctz(bits);
    if (low) mask.x &= bits - 1;
    else mask.y &= bits - 1;
    return item;
}

inline void short_tile(device Tile &tile, uint e, uint count, thread uint2 &mask) {
    uint a = take_item(mask);
    uint b = count > 1 ? take_item(mask) : a;
    uint c = count > 2 ? take_item(mask) : b;
    uint d = count > 3 ? take_item(mask) : c;
    tile.expert = e;
    tile.count = count;
    device uint2 *item = reinterpret_cast<device uint2 *>(tile.item);
    item[0] = uint2(a,b);
    item[1] = uint2(c,d);
    UNROLL for (uint i=2; i<8; i++) item[i] = uint2(d);
}

inline void short_plan(threadgroup uint *picks, threadgroup uint *totals,
                       device Tile *tiles, device uint *grid, uint e, uint sg, uint lane) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 mask = 0;
    uint before = 0, users = 0;
    if (e < 128) {
        threadgroup const uint4 *v = reinterpret_cast<threadgroup const uint4 *>(picks);
        UNROLL for (uint t=0;t<4;t++) {
            mask.x |= matches(v[2*t], v[2*t+1], e) << (8*t);
            mask.y |= matches(v[8+2*t], v[8+2*t+1], e) << (8*t);
        }
        users = popcount(mask.x) + popcount(mask.y);
        // Pack the quad and pair counts in one prefix. Neither can exceed 64.
        uint quads = uint(users >= 3) + uint(users >= 7);
        uint pairs = uint(users == 1 || users == 2 || users == 5 || users == 6);
        uint mine = quads + (pairs << 16);
        before = simd_prefix_exclusive_sum(mine);
        if (lane == 31) totals[sg] = before + mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        uint n = totals[0]+totals[1]+totals[2]+totals[3];
        UNROLL for (uint k=0;k<4;k++) {
            grid[3*k] = H / (k<2 ? 16 : THIN_ROWS);
            grid[3*k+1] = k<2 ? 0 : k==2 ? n & 65535u : n >> 16;
            grid[3*k+2] = 1;
        }
    }
    if (users == 0) return;
    UNROLL for (uint g=0;g<3;g++) if (g<sg) before += totals[g];
    uint quad = SPAN + (before & 65535u), pair = 2*SPAN + (before >> 16);
    short_tile(tiles[users > 2 ? quad : pair], e, min(4u,users), mask);
    if (users > 4) short_tile(tiles[users > 6 ? quad+1 : pair], e, users-4, mask);
}

kernel void plan_short(device const uint *ids [[buffer(0)]], device Tile *tiles [[buffer(1)]],
                       device uint *grid [[buffer(2)]], constant uint2 &a [[buffer(3)]],
                       uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 storage[16];
    threadgroup uint totals[4];
    threadgroup uint *picks = reinterpret_cast<threadgroup uint *>(storage);
    if (tid < 64) picks[tid] = tid < a.x*8 ? ids[(tid/8)*a.y + tid%8] : 128;
    short_plan(picks,totals,tiles,grid,tid,sg,lane);
}

kernel void route_short(device const float *zeta [[buffer(0)]], device const float *bias [[buffer(1)]],
                        device uint *ids [[buffer(2)]], device float *gamma [[buffer(3)]],
                        device Tile *tiles [[buffer(4)]], device uint *grid [[buffer(5)]],
                        constant uint2 &a [[buffer(6)]], uint tid [[thread_position_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 storage[16];
    threadgroup uint totals[4];
    threadgroup uint *picks = reinterpret_cast<threadgroup uint *>(storage);
    if (tid >= a.x*8 && tid < 64) picks[tid] = 128;
    if (sg < a.x) {
        uint off = sg*a.y;
        route_picks(zeta+off, bias, ids+off, gamma+off, lane, picks+sg*8);
    }
    short_plan(picks,totals,tiles,grid,tid,sg,lane);
}

// Untimed capture for the paired integration probe.
kernel void plan_copy(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) { dst[i]=src[i]; }
