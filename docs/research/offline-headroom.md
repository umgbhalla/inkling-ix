# How much faster can Base run on Hyperion?

There are two useful answers. A proof can establish the least work under
an explicit assignment. A timed experiment can show how much latency that
work costs here. Keep the assignment, its proof and the machine calibration
separate so a better assignment is still worth trying.

## A completed example

[Prompt attention](../../packets/E-LONG-GRID.md) used 24 [S] groups per
token, of which 16 [S] returned before computing. Each live group serves
one KV head and its queries. [Grid.lean](../../probes/chunk-mm/compact/Grid.lean)
proves the new map covers every job and attains the minimum of 8 [S]
groups per token **if a group serves at most one such job**. A different
work split is outside that theorem. The compiler also rewrites cache
addresses. [The AIR check](../../probes/chunk-mm/air-grid/README.md)
covers that difference, reflected bindings and the remaining operations.
The [symbolic checker](../../checker/README.md) also compares dense
and attention formulas at selected shapes and positions. Its assumptions
include the final compiler's choice of rounding for `llvm.fmuladd`.
Neither check proves the final device instructions for every input.

The [paired log](../../probes/chunk-mm/compact/results.txt) compares
the two real Metal kernels and full engine state. We enabled the compact
path only from 128 [S] tokens per chunk. The speed of a whole prompt
still varies. An [older instrumented chunk](../../probes/results/clean/METAL-perf2-engine-chunk3-u6-profile-gate/run-1.out)
illustrates why. History writes **and** attention took 30.873 ms out of
442.004 ms in stages [M]. Even deleting that whole interval, at fixed
cost for everything else, yields just 1.075x [E] on the stage total.
The profile changes the execution schedule. Use the current binary for a new forecast.

## A repeatable offline procedure

~~~text
pin model, inputs, compiler and settings
  -> check the work map, offsets, lifetimes and arithmetic order
  -> inspect emitted IR and reject deliberately altered fixtures
  -> compare intermediate bytes, cache state and continued generation
  -> run clean paired timing and a separate instrumented pass
  -> keep the faster passing shape, or retain the original
~~~

- Keep a fixed reference for each claim. The [exactness ladder](../../spec/00-principles.md)
  distinguishes a symbolic identity, agreement with C-mode, a numerical
  bound and observed behavior. A byte match against the prior GPU kernel
  addresses regression risk. Track agreement with the published model
  independently. A greedy match by itself misses latent cache corruption.
- Put proof tools, comparators, traces and performance counters outside
  serving. Ordinary speculative verification and the output shortlist's
  exact rescoring are part of computing the requested token. Removing
  either would change the algorithm.
- Use [ixprobe](../../probes/harness/ixprobe) and [paired steps](../../probes/chunk-mm/steps.swift)
  with the same checkpoint, table, positions and tokens. Include wrap,
  a partial chunk, a rejected draft and a continuation. Warm both orders.
  Exclude contaminated runs from timing. Report the paired changes and
  spread. Separate [CPU encoding](../../probes/chunk-mm/encode.swift),
  submit-to-completion, GPU timestamps and wall latency. Overlapping
  spans cannot be added.
- Refit the [performance search](../../spec/15-perf-search.md) when a
  counterexample survives the controls. Preserve its input and settings.
  A change of compiler, machine, checkpoint or arithmetic contract
  invalidates a cached decision until it is checked again.

## What a bandwidth number can say

For each region, compare elapsed time with
`max(estimated bytes / sustained bytes per second, operations / sustained operations per second)`.
Calibrate by working set, precision, group geometry, reduction order
and concurrency. A weighted count of reads is a model of demand. DRAM
traffic also depends on cache reuse, writeback, padding, and repeated
tiles. A sustained rate measured by a different kernel gives an optimistic
comparison. It cannot establish hardware optimality.

| Scenario | Inputs | Arithmetic only [E] |
|---|---|---:|
| Full matrix at the output | [Core weight subtotal](../../spec/01-model.md) 5,496,265,494 B [S], 480 GB/s [E] | 87.33 tok/s [E] |
| Earlier short-context model | [Weights plus local KV](../../probes/results/ROOFLINE-BASELINE.md), 5.66 GB [E], 500 GB/s [E] | 88.34 tok/s [E] |
| Screened head, one read of the tables | Dense 2,730,577,920 B [S], experts 1,839,368,982 B [S], screen 317,692,104 B [M], 500 GB/s [E] | 102.30 tok/s [E] on that subtotal |

The first row corrects the arithmetic behind the older 74 tok/s [E]
figure. The last row is deliberately incomplete. On this machine
`codes.bin`, `scales.bin` and `rowerr.bin` occupy 288,083,520,
28,808,352 and 800,232 bytes [M]. The metadata's table size omits
the row errors. Add shortlisted full rows, any fallback, KV reads,
scratch and synchronization when modeling the
[screened path](../../engine/kernels/head_screen.metal). None of these
rows is a measured generation rate.

[Neighboring tokens](../../probes/results/REAL-ACTIVATIONS.md) touched
28.8 distinct experts per visit for a width of 8 over 471 positions [M].
The independent draw model gives 51.6 [E]. Use actual routed tiles per
visit for valid and speculative rows, and measure reuse across visits
separately. Neither unique experts nor checkpoint size measures traffic.
Verification width counts positions of a single sequence. Request batch
size is a different axis.

## Controls rerun on this machine

All results in this table are [M] on Hyperion, macOS build 25F84 [M].
They use isolated probes. See the [raw control logs](weight-controls.txt) and linked reproduction commands. The
expert and dense controls have different reductions from some production
kernels and their times do not predict full-engine performance.

| Test | Control and result | Consequence |
|---|---|---|
| [Block codec](../../probes/weights/blockpack/README.md) | All 994 [M] BF16 tensors round-tripped. 3,854,435,328 B [M] became 2,898,760,904 B [M] including descriptors. | A storage win can survive an exact byte check. |
| [Cold sweeps](../../probes/weights/blockgemv/FIXED.md) | Paired raw vs fixed blocks, dense 3,029.38 vs 3,752.88 us [M], full head 1,780.62 vs 1,979.79 us [M]. Output bits matched. | Keep raw in this comparison. The fixed GPU layout differs from the variable-width CPU codec. |
| [Expert dispatch](../../probes/weights/experts/README.md) | Pair vs eight, W13 84.82 to 62.06 us [M], W2 50.79 to 34.80 us per visit [M]. All 294,912 [M] output words matched. | Holding codes and inputs fixed isolates mapping and unpack work. Test the real routing distribution before adoption. |

## Sources to use at design time

| Problem | Useful precedent | What remains local |
|---|---|---|
| Check the emitted program | [TensorLean](https://arxiv.org/abs/2612.05654) and [implementation](https://github.com/TensorLean/TensorLean) separate races, termination, real arithmetic and rounding. [VeriTile](https://arxiv.org/abs/2612.23724) gives a Lean embedding for Triton. | Both require a language model specific to their target. Neither checks a Metal binary. Preserve dependencies and floating-point order explicitly. |
| Which rewrites are legal? | [Volta paper](https://arxiv.org/abs/2511.12638) and [code](https://github.com/willtunnels/volta/blob/c09155917ae45137c5535f4649982b8e51947e28/README.md#L23-L33), [Taming Bitwise Behavior](https://arxiv.org/abs/2609.11356) and [Certunda](https://arxiv.org/abs/2612.12468). | Real identities, a reconstructed accumulator and a single correctly rounded result give different contracts. Use a high-precision oracle offline. Preserve the specified rounding points in the engine. |
| Workload cost | [SOLAR](https://arxiv.org/abs/2606.26383) and [code](https://github.com/NVlabs/SOLAR), [TileSight](https://arxiv.org/abs/2607.22432) and its [reuse model](https://github.com/tile-ai/TileSight/blob/75428c41b7a1127497151a3db4316a1223d342cf/tilesight/modeling/cache/tile_reuse_distance.py). | Validate graph semantics, work counts and machine calibration independently. Test predicted reuse by varying footprint and order at fixed useful work. |
| Device calibration | [Rigel](https://arxiv.org/abs/2606.12765) and [metal-benchmarks](https://github.com/philipturner/metal-benchmarks). | Reproduce representative shapes locally. Smaller operands need not imply higher arithmetic throughput. |
| What is optimal? | [SCCL](https://arxiv.org/abs/2008.08708) and [MSCCL tools](https://github.com/microsoft/msccl-tools) search communication schedules under topology constraints. [Saha and Ye](https://proceedings.mlr.press/v235/saha24a.html) bound attention transfers in a two-level memory model. | Exhibit a feasible schedule and rule out a cheaper one under the same constraints. State the cache regime. Neither result establishes Metal elapsed time. |

For the corresponding dispatch experiments see [Megakernels](megakernels.md).
For assumptions that survive these checks see [the formal system](../../spec/16-formal-system.md)
and [the kernel-checking plan](../../spec/19-compounding.md).
