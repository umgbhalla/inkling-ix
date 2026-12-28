// Synthetic grid-barrier probe: 40 persistent threadgroups, bounded atomic barrier,
// compared with the same stages as separate dispatches using memoryBarrier(buffers).
#include <metal_stdlib>
using namespace metal;

constant uint G = 40;
constant uint TPG = 32;
constant uint H = 2304;
constant uint NT = G * TPG; // 1280 threads

struct GridArgs { uint n; uint spin_limit; };
struct StageArgs { uint stage; };

// state indices: 0 count, 1 generation, 2 failed, 3 passed, 4 timeouts, 5 entered
inline bool grid_barrier(device atomic_uint *state, uint spin_limit) {
    device atomic_uint *count = &state[0];
    device atomic_uint *gen = &state[1];
    device atomic_uint *failed = &state[2];
    device atomic_uint *passed = &state[3];
    device atomic_uint *timeouts = &state[4];

    if (atomic_load_explicit(failed, memory_order_relaxed) != 0) return false;
    uint my_gen = atomic_load_explicit(gen, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    uint old = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
    if (old == G - 1) {
        atomic_store_explicit(count, 0u, memory_order_relaxed);
        if (atomic_load_explicit(failed, memory_order_relaxed) != 0) return false;
        atomic_fetch_add_explicit(passed, 1u, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_fetch_add_explicit(gen, 1u, memory_order_relaxed);
        return true;
    }
    for (uint spins = 0; spins < spin_limit; spins++) {
        if (atomic_load_explicit(failed, memory_order_relaxed) != 0) return false;
        if (atomic_load_explicit(gen, memory_order_relaxed) != my_gen) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            return true;
        }
    }
    atomic_store_explicit(failed, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(timeouts, 1u, memory_order_relaxed);
    return false;
}

inline float real_sum(device const float *in, device const float *fixed, uint c) {
    float now = 0;
    now += in[c];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 7; k++) now += fixed[k * H + c];
    return now;
}

// Persistent empty stage: one thread per group exchanges with the next group.
// Only thread 0 touches state; all group threads branch on the threadgroup bool.
kernel void persistent_empty(device float *A [[buffer(0)]], device float *B [[buffer(1)]],
                             device float *hist [[buffer(2)]], device atomic_uint *state [[buffer(3)]],
                             constant GridArgs &args [[buffer(4)]],
                             uint g [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]]) {
    threadgroup uint keep_going;
    if (tid == 0) atomic_fetch_add_explicit(&state[5], 1u, memory_order_relaxed);
    for (uint s = 0; s < args.n; s++) {
        if (tid == 0) {
            device const float *in = (s & 1u) == 0 ? A : B;
            device float *out = (s & 1u) == 0 ? B : A;
            float v = in[(g + 1u) % G] + 1.0f;
            out[g] = v;
            hist[s * G + g] = v;
            if (s + 1 < args.n) {
                bool ok = grid_barrier(state, args.spin_limit);
                keep_going = ok ? 1u : 0u;
            }
        }
        if (s + 1 < args.n) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (keep_going == 0) break;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Persistent real small kernel: real sum_experts_row arithmetic, spread over 40 groups.
// Only thread 0 touches state; all group threads branch on the threadgroup bool.
kernel void persistent_real(device float *A [[buffer(0)]], device float *B [[buffer(1)]],
                            device float *hist [[buffer(2)]], device atomic_uint *state [[buffer(3)]],
                            device const float *fixed [[buffer(4)]], constant GridArgs &args [[buffer(5)]],
                            uint g [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint gid [[thread_position_in_grid]]) {
    threadgroup uint keep_going;
    if (tid == 0) atomic_fetch_add_explicit(&state[5], 1u, memory_order_relaxed);
    for (uint s = 0; s < args.n; s++) {
        device const float *in = (s & 1u) == 0 ? A : B;
        device float *out = (s & 1u) == 0 ? B : A;
        uint r = (gid + s * TPG) % NT;
        uint c0 = r;
        float v0 = real_sum(in, fixed, c0);
        out[c0] = v0;
        hist[s * H + c0] = v0;
        uint c1 = r + NT;
        if (c1 < H) {
            float v1 = real_sum(in, fixed, c1);
            out[c1] = v1;
            hist[s * H + c1] = v1;
        }
        if (s + 1 < args.n) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (tid == 0) {
                bool ok = grid_barrier(state, args.spin_limit);
                keep_going = ok ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (keep_going == 0) break;
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
    }
}

kernel void stage_empty(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                        device float *hist [[buffer(2)]], constant StageArgs &args [[buffer(3)]],
                        uint g [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    if (tid == 0) {
        float v = in[(g + 1u) % G] + 1.0f;
        out[g] = v;
        hist[args.stage * G + g] = v;
    }
}

kernel void stage_real(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                       device float *hist [[buffer(2)]], device const float *fixed [[buffer(3)]],
                       constant StageArgs &args [[buffer(4)]],
                       uint gid [[thread_position_in_grid]]) {
    uint r = (gid + args.stage * TPG) % NT;
    uint c0 = r;
    float v0 = real_sum(in, fixed, c0);
    out[c0] = v0;
    hist[args.stage * H + c0] = v0;
    uint c1 = r + NT;
    if (c1 < H) {
        float v1 = real_sum(in, fixed, c1);
        out[c1] = v1;
        hist[args.stage * H + c1] = v1;
    }
}
