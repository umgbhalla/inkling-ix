# Stay-alive kernel: bounded-loop wait design (one page)

Goal: keep a fixed grid of GPU threadgroups resident across a chain of small
dependent stages, replacing per-stage dispatch/barrier costs with in-kernel
barriers. The warm `grid_barrier_probe` measured 0.27-0.82 us per real stage
[M], 0 wrong values, 0 timeouts and all 40 groups at every barrier (1194/1194
per run). The longest proposed chain is the 15 small stages of one bank-control
visit, x24 visits = 360 barriers, 0.10-0.30 ms/token [E]; all ~781 small-stage
barriers in a token give 0.21-0.64 ms/token [E].

## Why a bounded loop is required

Apple9 (M4 Max) publishes no forward-progress guarantee for threadgroups
(`Compute shader forward progress guarantees: Apple11 only`) [S]. If fewer
than G threadgroups are actually resident, an unbounded grid-wide spin-wait
can deadlock the command buffer. The kernel must therefore wait only for a
bounded number of polls and must be able to leave cleanly and report failure.

## Grid and state

- Launch G = 40 threadgroups x 32 threads (the probe configuration; one group
  per GPU core on this M4 Max) as one compute dispatch. A production chain uses
  the same fixed grid for every stage in that chain, with work assigned to
  groups by stage; stages that need more threads/group keep a separate kernel
  or use a specialized persistent grid. The first target is the scratch-only
  bank-control chain (`attn_res`/`pair_norm`/controller down/up/rms_norm),
  not KV/history writers.
- A small shared state buffer has six 32-bit counters: `arrived`, `generation`,
  `failed`, `passed`, `timeouts`, `entered`. Host clears it before the dispatch.
  No kernel reads a stage's output before `generation` advances.

## Wait protocol (all loops bounded)

```
threadgroup uint keep_going; // one per threadgroup; only tid 0 touches state
if (tid == 0) {
    my_gen = atomic_load(generation, relaxed)
    atomic_thread_fence(device, seq_cst)
    old = atomic_fetch_add(arrived, 1, relaxed)
    if (old == G - 1) {             // last arriver releases stage
        atomic_store(arrived, 0, relaxed)
        if (atomic_load(failed, relaxed) != 0) keep_going = 0;
        else {
            atomic_fetch_add(passed, 1, relaxed)
            atomic_thread_fence(device, seq_cst)
            atomic_fetch_add(generation, 1, relaxed) // release
            keep_going = 1;
        }
    } else {
        keep_going = 0;
        for (uint spins = 0; spins < spin_limit; spins++) { // bounded
            if (atomic_load(failed, relaxed) != 0) break;
            if (atomic_load(generation, relaxed) != my_gen) {
                atomic_thread_fence(device, seq_cst) // acquire
                keep_going = 1;
                break;
            }
        }
        if (keep_going == 0 && atomic_load(failed, relaxed) == 0) {
            atomic_store(failed, 1, relaxed)
            atomic_fetch_add(timeouts, 1, relaxed)
        }
    }
}
threadgroup_barrier(mem_threadgroup)
if (keep_going == 0) break;       // all threads leave together
```

- All threads in a group do the device fence before/after a stage that other
  groups read, then a threadgroup barrier; only tid 0 updates the six counters,
  and a threadgroup barrier broadcasts `keep_going`.
- The poll loop is `for (spins = 0; spins < spin_limit; spins++)`; default
  probe `spin_limit = 10000`, no unbounded while/do. If a group is not resident,
  the resident groups reach the limit, set `failed`, and exit; the command
  buffer still completes.
- After the decrement of `arrived` by the last arriver, the next stage starts
  only after the generation release/acquire fence, so every group's writes are
  visible before any group reads them. The stage loop itself is `for (s = 0;
  s < n; s++)` with `n` passed in `GridArgs`, also bounded.

## Failure handling: redo the whole token

A timed-out chain cannot redo only its own stages: later dispatches in the same
command buffer already consumed its scratch output and wrote KV/history. The
CPU therefore discards the whole token attempt and re-encodes the **whole
token from its position**. Every per-token write is keyed by the absolute
position (or visit + position), so a second run overwrites the same rows with
the same bits; no append-only or relative state is kept:

| Writer | Rows/address (fixed by position) | Redo effect |
|---|---|---|
| KV keys/values (`kv_store`, `attention_one`/`attention_chunk`) | visit `v` row `KVLayout.offset(v, pos+t)`: global `pos+t`, local `(pos+t) % 1280`; [S] | same rows overwritten; causal attention only reads earlier/current rows, which the redo writes first |
| History rings (`history(v, 0..3)`: k conv, v conv, attention-output conv, MLP-output conv) | 4 streams per visit, `PAST=32` slots, index `(pos+t) % PAST`; [S] | same slots overwritten; a check is at most 29 tokens (`draft=29<32`), so pre-step lags `pos-3..pos-1` are never clobbered and ring collisions are absent |
| Drafter feature ring (`draft_keep`) | `FEATS=512` rows, `((pos+t) % FEATS) * rowFloats + part*H + c`; [S] | same rows overwritten with the same features; the CPU also restores `drafter.ready` to its pre-attempt value if the failed attempt advanced it at encode time |
| `token` buffer | one `UInt32` per lane (`token[lane*4]`), same lane on redo | overwritten with the same picked id |
| `generated` buffer | `generated[pos+t]` for each checked/generated position (fixed by `pos`); [S] | same indices overwritten; `write()` has not appended/consumed an attempt until the command succeeds |
| Scratch arena / `pairGrid` / `ids` and expert grids | rebuilt from scratch in visit order on every encode/run | overwritten before each read; read-only weights, FP8 table, head table are never written |

If a second plain command buffer is already in flight behind the failed token,
the CPU awaits both, discards their unscreened results, and redoes every
affected whole token from the earliest position in queue order. Since all
writes above are fixed by position, the redo cannot see a partially applied
first attempt; `text`/`generated` are only read after the redo completes. The
old separate-dispatch path is then used for the redone token (or plain
encode), so tokens remain bit-identical.

## Sticky failure

`failed` is monotonic for one attempt (cleared by the host only before a new
attempt). The group that exhausts `spin_limit` sets `failed=1` with a release
fence before incrementing `timeouts`. Every wait loop checks `failed` on entry
and on every poll; the last-arriver branch also checks it before releasing
`generation`. Once set, every later chain/stage in the kernel checks `failed`
first and exits immediately without doing work or waiting at another barrier;
the command buffer still completes, and the host detects `failed/timeouts`
and takes the whole-token redo path. All stage and chain loops are bounded
`for` loops, and `failed` can only move 0 -> 1.

## Safety and verification

- Bits must equal the existing kernels exactly: same thread per channel, same
  chain fold order, no reassociation/fast math (`-fno-fast-math`, pinned
  contraction where the stock kernel pins it). Compare all stage history
  words, scratch regions, KV/history, final state and tokens against the
  separate-dispatch path.
- `probes/megakernel/ix-metal/grid_barrier_probe.metal` already implements this
  protocol (`grid_barrier`, `persistent_empty`, `persistent_real`), with
  `spin_limit` and round count as arguments. Its warm receipts are
  `probes/results/clean/MK-grid-barrier-warm` (2 runs); earlier cold-clock run
  is superseded [M]. A production probe adds failure injection (a
  deliberately tiny `spin_limit` or pinned group) to check that `failed`,
  `timeouts`, clean exit and the whole-token redo all behave.

Status: design page only; no engine edit. Build after review with the existing
pair-probe/byte gates and low-priority rules.
