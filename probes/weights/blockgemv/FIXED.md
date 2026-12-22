# Fixed-width BF16 and paired raw GEMV

The full-head result alone cannot tell us whether to compress every dense
projection. The decision uses separate sweeps for each working set. Compare
against the faster of the original and paired raw kernels, using the
[original threshold](../../results/PERF2-IXLEAN-KERNELS.md) of 0.85 [S]
times raw on both. All three paths use the same weights and inputs.

## Storage and arithmetic

Block constants and layout here are [S]. There are 64 words per block.
The descriptor table has a 32-bit entry per block. Each block has a reserved
96-byte payload. For exponent spans up to 15, the descriptor is the maximum
exponent. Store 64 sign/mantissa bytes and 32 bytes of paired exponent deltas.
The earlier weight in a pair takes the lower nibble. For wider spans, store
the whole block in a raw side table, leave the reserved slot empty and set
the descriptor to the side index shifted left by 8. Index 0 is a dummy
block for regular reads. This design includes the cost of unused slots,
the dummy block and the side table. A per-word escape list has different costs.

The kernel selects the complete word before the multiply. This keeps the
original order even for exceptions. The [scalar proof](../../../lean/spec/IxSpec/BlockCode.lean)
applies to regular codes. This probe compares the bits against the raw
kernel [M] and includes an independent CPU cancellation case. The paired raw kernel
reads the original words with the same thread mapping and unrolling as
the fixed decoder. This separates gains from changing the schedule from
gains due to compression.

## Cold sweep

Use the [build and lease commands](README.md#reproduce-on-the-target-mac)
with `sweep` in place of `full`. Concatenate each run's meta and out files
into a log. Use `python3 summarize.py LOG...` from this directory. It rejects
contaminated or incomplete runs.

Read each layer BF16 matrix of at least 1000000 [S] bytes once per dense
pass. The head pass reads the full padded matrix once. Reuse across passes
is separated by a working set larger than the cache. No forced cache flush.
The input vector is synthetic and fixed. Each pass is one command buffer
with a separate output per matrix. GPU time excludes the CPU encoding,
packing and bit checks. Wall time runs from commit through completion.
After a reference pass and 3 [S] warm-ups, rotate the starting path across
9 [S] timed rounds. All subsequent outputs must match the first raw pass.
Negative indices in the logs mark the reference and warm-ups.

| Pool [M] | Matrices | Output rows | Raw bytes | Fixed bytes | Side blocks |
|---|---:|---:|---:|---:|---:|
| Dense | 144 | 261120 | 1288175616 | 1010296064 | 30394 |
| Head | 1 | 201024 | 926318592 | 726176640 | 19454 |

## Decision

**Keep raw.** The paired raw path consistently reduced dense sweep time
relative to the original kernel. Fixed width failed the repeated gate
against paired raw. It won on the head in only one of the three clean
sweeps [M]. None met the threshold on both workloads. This supersedes
the promising result from the isolated head timing.

Warm GPU median per complete pass in microseconds [M] on Mac16,6 [M],
build 25F84 [M], Apple Metal 32023.883 [M]. All bit comparisons passed.
Each row links to the full paired timings, including first-pass and wall
times. Ratios use the faster raw median from that run.

| Pass | Original raw | Paired raw | Fixed | Fixed / best raw |
|---|---:|---:|---:|---:|
| [Dense A](sweep-cold1.txt) | 3684.00 | 2969.29 | 2664.96 | 0.898 |
| [Dense B](sweep-cold2.txt) | 4533.79 | 3440.50 | 3938.21 | 1.145 |
| [Dense C](sweep-cold3.txt) | 5126.04 | 3723.79 | 4283.42 | 1.150 |
| [Head A](sweep-cold1.txt) | 1805.50 | 1768.79 | 2026.50 | 1.146 |
| [Head B](sweep-cold2.txt) | 1836.00 | 1792.75 | 2180.58 | 1.216 |
| [Head C](sweep-cold3.txt) | 1773.83 | 1770.21 | 1426.38 | 0.806 |

The harness permitted load averages up to 5 [S] for A and 4 [S] for B and C.
All passed the original competing CPU and GPU checks. Absolute times varied
substantially even on clean runs. This is a probe result only. No production
plan or model execution changed.
