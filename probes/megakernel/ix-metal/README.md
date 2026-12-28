# attn_res / attn_res_norm multi-threadgroup probe

## Recorded warm stay-alive result (ix-lean #1409)

`probes/results/clean/MK-grid-barrier-warm`, two runs: 0 wrong values, 0 timeouts, all
40 groups in at every barrier (1194/1194 per run). Warm real-stage delta at N=200 was
0.82 and 0.27 us per stage; empty 0.76 and 0.46 us. The earlier not-faster result was a
cold clock; the warm result is faster. 781 barriers times 0.27-0.82 us gives at most
0.2-0.6 ms per token [E]. The stay-alive ceiling is 2-5% end-to-end [E], so this work is
stopped; no engine code.

Pre-check: `probes/results/ENGINE-ATTRES-BCAST.md` broadcast reductions/softmax inside
one 768-thread group; `ENGINE-BANKRES.md` fused two bank queries and lost;
`ENGINE-ATTN-NORM.md` fused attn_res+rms_norm into one group and gained 0.25 ms;
`E-RES-GRID` packed multiple tokens into one dispatch and was rejected for higher wall
time (packets/E-RES-GRID.md). None split one token's attn_res/attn_res_norm call across
more threadgroups.

## Result: killed [M]

Two clean=0 runs (`probes/results/clean/MK-attnres-split3`: external Chrome used 100% of
one CPU core, runs agree within 0.1%). All outputs byte-identical in all 8 comparisons.
Old/new us per dispatch, median of both orders:

| case | old [M] | new [M] | speedup [M] |
|---|---:|---:|---:|
| res2 | 26.04 | 24.20 | 1.076x |
| res3 | 29.95 | 26.89 | 1.114x |
| norm_add | 21.85 | 21.48 | 1.017x |
| norm_noadd | 21.69 | 21.31 | 1.018x |

Kill rule was 1.3x, so the idea is **killed**. Reason from the code: each of the 3 groups
repeats the whole load, reduction and softmax; only the final output writes are split.

## E1 step 1 quantiser load-first: killed [M]

Two clean=0 runs (`probes/results/clean/MK-quant-loadfirst`, external CPU core busy;
runs agree). Outputs byte-identical for both kernels in both orders, 16 rows with random
values, ties, zeros, denormals and tiny/large values (147,456 bytes each).

| kernel | old [M] | new [M] | speedup [M] | saved [M] |
|---|---:|---:|---:|---:|
| quant_nvfp4 | 2.415 | 2.382 | 1.014x | +0.033 us |
| quant_mxfp8 | 5.969 | 8.290 | 0.720x | -2.32 us |

Kill rule was <1 us saved per call, so load-first is killed. Router product alone:
3.07 us [M]. Router + quant_nvfp4 together: old 4.18 / new 4.10 us; router +
quant_mxfp8 together: old 7.11 / new 9.52 us [M]. Engine profile totals for the same
stages are 8.3 us (nvfp4) and 9.6 us (mxfp8) [M], while the hot-loop quantisers are
2.4 and 6.0 us [M].

## Next probe: small-kernel chain cost

## Grid-barrier persistent probe (awaiting loop review)

`grid_barrier_probe.metal` / `grid_barrier_probe.swift`: one dispatch of 40
threadgroups x 32 threads keeps 40 groups alive for N = 2, 20, 200 dependent stages.
Barrier: monotonic per-run `count`/`generation` atomics (state indices 0..5), device
fence (`atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
thread_scope_device)`), bounded `for (spins=0; spins<spin_limit; spins++)` wait; on
exhaustion sets `failed=1` and leaves. `threadgroup_barrier` brackets the grid barrier;
only thread 0 touches atomic state and writes one threadgroup `keep_going` bool that all
threads branch on. Kinds: empty neighbor-ring exchange, and real `sum_experts_row`
arithmetic split over threads with per-stage group rotation. Separate-dispatch arm
encodes the same 200 stages as 200 dispatches with `memoryBarrier(buffers)` in one
concurrent encoder. Compare every stage history float bit pattern to the CPU sequence,
report entered/passed/timeouts/failed and us/stage for both, with a 50 ms GPU-per-command
-buffer guard. `warm_load.metal` reads 64 MiB per dispatch in its own command buffers,
calibrated to ~30 ms, run before each paired round; persistent and separate alternate
order per round, 6 rounds default. Defaults: rounds=6, spin_limit=10000. Run only after
ix-lean approval.

## Small-kernel chain result: pipeline switching killed [M]

Two clean runs (`probes/results/clean/MK-stage-chain`), one concurrent encoder with
barriers and total GPU time only. `REMEDY_BYTES rms=true pair=true` in both runs.
Run 1/2 measured per-stage: AAAA 283.6/321.4 us for 96 stages (2.95/3.35 us each),
BBBB 360.8/370.2 us (3.76/3.86), ABAB 295.0/349.5 us (3.07/3.64); ABAB costs no more
per stage than AAAA/BBBB. SIX cycle 539.7/644.0 us; heavy-read-separated 320.7/409.9 us
for 24 stages; fresh-input ABAB 310.2/387.7 us. Negative deltas against the earlier
ALONE sums reflect clock warming during the probe; the relative chain comparison is the
result. Same-pipeline selector ABAB was slower (339.0/416.1 us) than separate-pipeline
ABAB (295.0/349.5), so pipeline switching is not the hidden cost and the selector remedy
loses. Killed. `stage_chain.metal` defines real `chain_rms_norm`, `chain_pair_norm`, `chain_route`,
`heavy_read` (20 MiB), and `small_switch` (one pipeline selecting rms_norm/pair_norm by
a constant value). `stage_chain_probe` loads the three metallibs, uses one concurrent
encoder with barriers and total GPU time only, and compares AAAA, BBBB, ABAB, a six-kernel
cycle, heavy-read-separated small kernels, and a dependent fresh-input ABAB, each against
the sum of its parts run alone. It also compares the separate-pipeline ABAB against the
one-pipeline selector remedy and byte-checks the remedy outputs.

Build inside this folder only, low priority:

    bash probes/megakernel/ix-metal/build.sh

Run only after ix-lean grants the GPU slot:

    probes/megakernel/ix-metal/build/stage_chain_probe \
        probes/megakernel/ix-metal/build/attn_res_split.metallib \
        probes/megakernel/ix-metal/build/quant_probe.metallib \
        probes/megakernel/ix-metal/build/stage_chain.metallib


`attn_res_split.metal` defines old `attn_res_old`/`attn_res_norm_old`, new
`attn_res_new3`/`attn_res_norm_new3`, and `empty_stage`. `attn_res_split_probe` byte-compares
all outputs in both orders. `engine_like_probe` has two modes:

- `gap`: old res3/norm_add in serial short/long and concurrent short/long bursts, plus
  Profile.swift-style `MTLCounterSampleBuffer` encoder timestamps, to explain 22-30 us
  here vs ~10 us per stage in run 084.
- `floor`: empty kernel plus one `memoryBarrier` (and no-barrier control) at 1, 9, 24 and
  64 groups, in one concurrent encoder like `engine/Engine.swift`, for 32 and 256 threads
  per group.

Existing answer checked: `METAL-UNDOC.md` has only host commit wall (100 us classic) and
`METAL-PERF2.md` has host ring submission (28.4 us/step for 8 empty dispatches), not a
per-stage GPU floor by group count. Older `barrier_cost.swift` (cited in
`ENGINE-ATTENTION-BARRIER.md` and `docs/research/megakernels.md`) measured 1 group x 32
threads: 0.38 us no barrier vs 3.4-4.0 us memoryBarrier [M].

Build inside this folder only, low priority:

    bash probes/megakernel/ix-metal/build.sh

Run only after ix-lean grants the GPU slot:

    probes/megakernel/ix-metal/build/engine_like_probe \
        probes/megakernel/ix-metal/build/attn_res_split.metallib all

## NVFP4 expert read-only control: result [M]

Earlier receipt `MK-expert-read` is **INVALID**. The first build called `makeCheck` for
both widths before either timing loop, and both calls wrote the shared `distinctBuf`,
`tilesBuf` and `gridBuf`. Width 4 overwrote width 8's job list before width 8 ran, so
the width-8 rows reported 8.6-9.0 ms and ~615-681 GB/s with 148,608 read rows and 73,728
real rows zero. Do not use those numbers. ix-lean found and fixed this (#1434): the
probe now fills the job buffers right before each width's own runs, and validation fails
if any expected row is zero or non-finite.

Valid receipts: `probes/results/clean/MK-expert-read-fixed`, 2 clean runs (`rounds=5`)
[M]:

| width | distinct total (mean) | tiles total (mean) | read GB | real GB | read ms run1/run2 | real ms run1/run2 | read GB/s run1/run2 | real GB/s run1/run2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1184 (26.91) | 1355 (30.80) | 5.303 | 6.069 | 10.878 / 10.974 | 15.264 / 15.275 | 487.5 / 483.2 | 397.6 / 397.3 |
| 4 | 811 (18.43) | 811 (18.43) | 3.632 | 3.632 | 7.686 / 7.667 | 8.965 / 8.890 | 472.6 / 473.8 | 405.2 / 408.6 |

Both runs reported `READ_CHECK zero=0 nonFinite=0` and `REAL_CHECK zero=0 nonFinite=0`
at both widths [M]. Total GPU was 493.5 and 505.3 ms, under the 700 ms budget [M].
Width-8 read median is about 10.9 ms, under the 12.5 ms kill rule; the measured read
floor sits about 4.3 ms below the real expert kernels at width 8 and about 1.25 ms below
at width 4 [M].

Design of `expert_read_probe.metal` / `expert_read_probe.swift`: probe-only lower-bound
control for the 44 NVFP4 layer visits of a check. It reads each distinct expert once per
visit: w13 and w2 4-bit codes and E4M3 scales from the real Instruct checkpoint, using
the same row grouping as today's thin kernels (`THIN_ROWS=8`, 288 groups of 32 threads
per expert). Each load feeds a cheap XOR/sum stored to an output buffer so it cannot be
removed. `read_w13` and `read_w2` run as separate stages in one concurrent encoder with
a `memoryBarrier(scope: .buffers)` barrier between them and after the visit stage, like
the engine's expert stages. The same arm runs today's real `expert_nvfp4_{8,4,2}` kernels
on the same job list (engine tile layout `[16,8,4,2]` at `[3,0,1,2]*SPAN`, engine
indirect grid, by the engine's `active.count > width/2` rules) with the exact scratch
stride and offsets for cap 263 (`arenaBytes=1603584`, stride `400896` floats).

Routes are the first 44 (`NVFP4`) visits of the recorded problem-0 check in
`../inkling-ix-perf/drafters/narrow/raw/ixnv-stage-a2.out` (start 136, cap 263); the
last 4 visits (layers 20-23) are MXFP8 and excluded. `routes8.txt` and `routes4.txt` have
48 lines each; the probe uses lines 0..43 and checks layer order prelude 0-5, core
6-17 x3, coda 18-19. Widths 8 and 4 run in the same process, alternating read/real order
per round, with a 64 MiB calibrated warm load first and before each paired round.

Max GPU budget is 0.7 s per run (all warm calibration, warm loads and timed arms are
summed in `TOTAL_GPU_MS`; the probe exits nonzero if over 700 ms). Default 3 rounds; the
valid receipts used 5 rounds. Kill rule: width-8 median read-only time > 12.5 ms prints
`KILL_READ_OVER_12_5_MS`. Output checks require finite read sums, nonzero read sums and
nonzero finite real rows; any zero expected row now fails the run.

Build inside this folder only, low priority:

    bash probes/megakernel/ix-metal/build.sh

Run only after ix-lean grants the GPU slot (about 0.3-0.5 s GPU expected [E]):

    probes/megakernel/ix-metal/build/expert_read_probe \
        ~/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors \
        engine/build-instruct/ix.metallib \
        probes/megakernel/ix-metal/build/expert_read_probe.metallib \
        probes/megakernel/ix-metal/routes8.txt \
        probes/megakernel/ix-metal/routes4.txt 3

SHA-256 (`[M]` at build after the fix):
- `expert_read_probe.metal` `55f942bec61652a0b1d44455ec61a38ab9ae819dc29c6ba8f4efb93a60b5aeb0`
- `expert_read_probe.swift` `49bc406a5352b926126773e4db28cdff699bb3ca9328ebf25f3bec22e707a086`
- `routes8.txt` `feb52039f0ba4459bc6b4beef672a6ab20e6c50fffe2d241c872328ca162cde4`
- `routes4.txt` `775d3a0a170466213936b68f861502a80e0a7805396cc3d4ea0b0b1bc0ceeff3`
- `build/expert_read_probe.metallib` `965ee149da13eaf855d8f10aa6bbf43984d0ee9b30aec2a6065c91d8287620df`
- `build/expert_read_probe` `72b0545455f3f32417a685cf4879381374142d66918bde31094e2f96936f72b5`
