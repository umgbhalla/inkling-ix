# attn_res / attn_res_norm multi-threadgroup probe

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
