# Wide NVFP4 prompt tiles

The [prompt profile](../prompt-cost/costs.csv) puts `rowpair_nvfp4_16`
first for projected savings at all sampled positions. This lab changes
only that kernel and the corresponding planner instructions. The source
snapshot is `fbe0c22` [S]. All measurements use Instruct weights.

## What the profile tells us

The matrix prompt at position 9728 has 44 NVFP4 visits, with 256 tokens,
8 selections per token and 128 possible experts per visit [S]. There are
16 users per expert on average, including unused experts [S]. The original
receipts give aggregate counts for each class. They do not identify which
experts occur more than once. The lab captures that histogram before timing.

| Position [S] | Wide tiles [M] | Active slots [M] | Padded slots [M] | Groups per wide dispatch [M] |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 5306 | 79816 | 5.98% | 8136 to 9072 |
| 4608 | 5298 | 79717 | 5.96% | 8280 to 9144 |
| 9728 | 5252 | 78864 | 6.15% | 8208 to 9072 |

At the last position there are 8248 tiles across all classes [M]. At
most 5632 visit-experts can be active [S], so at least 2616 tiles read
an expert again, or 11.72 GB [E] of codes and scales across both
projections. Repeated requests may hit cache. The existing
[wide expert study](../../wide-expert/RESULTS.md) found little sensitivity
to scheduling tiles of the same expert close together.

A group computes 32 rows for 16 users and splits K into 8 independent
chains [S]. Total work includes padded columns.

| Projection | K [S] | Groups per tile [S] | MMA instructions per group [S] | FLOP per group [S] |
| --- | ---: | ---: | ---: | ---: |
| W13 | 2304 | 72 | 2304 | 2359296 |
| W2 | 1152 | 72 | 1152 | 1179648 |

At the last position that is 756288 groups and 1.338 TFLOP [S]. Even
the smallest dispatch supplies 205 groups per core on average across
40 cores [E]. There is ample grid parallelism. Register and threadgroup
memory limits still constrain occupancy. Each group of output rows
requests the same inputs again. Across both projections this amounts
to 83.64 GB [E] before cache reuse. Unpacking and scaling weights, the
barrier, writing and reading partial sums and reducing them also take time.

The 133.32 ms profile [M] implies 10.04 TFLOP/s [E]. At the measured
[15.6 TFLOP/s matrix peak](../../results/CLEAN.md) [M], the arithmetic
alone takes at least 85.78 ms [E]. This accounts for 35.89 ms [E] of
the 83.43 ms gap above the nominal 49.89 ms memory floor [E] even with
perfect overlap. That leaves at most 47.54 ms [E] to recover at the
same arithmetic count. Padding contributes 5.28 ms [E] at peak, already
included in the arithmetic estimate. The profile had other CPU load.

## Constraints and variants

[Apple's Metal feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=7)
place M4 in Apple9 and list 1024 threads and 32 KiB threadgroup storage
as upper limits [S]. The host checks the compiled pipeline's actual
thread width, maximum threads and static allocation before selecting it.
The [MLX dispatch](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/quantized.cpp#L2200-L2205)
uses a 16 by 32 by 32 tile for gathered quantized weights [S]. Its
[FP kernel](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/fp_quantized.h#L1719-L1773)
stages padded inputs and weights in threadgroup memory. Here the
production kernel already uses FP32 matrix units, with 8 by 8 tiles [S].
The alternatives retain its accumulation order and register decoding.

| Form | Rows [S] | Users [S] | Threads [S] | Partial sums [S] | Work shared |
| --- | ---: | ---: | ---: | ---: | --- |
| Stock | 32 | 16 | 256 | 16 KiB | Inputs across rows |
| rows | 64 | 16 | 256 | 32 KiB | Twice as many rows per input |
| users | 32 | 16 or 32 | 256 | 32 KiB | One weight decode for adjacent wide tiles of one expert |
| scale | 32 | 16 | 128 | 16 KiB | One scale lookup for adjacent chains |

The paired-user planner marks the second tile with zero count. Its
groups return before loading weights. A tail of 8 users or fewer [S]
stays in its original class. The scale variant assigns two chains to
each SIMD group. Every reduction still reads the eight chains in order.

## Reproduce

Run from the repository root [S].

```sh
python3 -B probes/flame/row-lab/check.py
bash probes/flame/row-lab/build.sh
```

The coordinator sets `MODEL` and `PROMPT` to the same weights and prompt
as the cost profile. Only the coordinator runs the GPU command [S].

```sh
bash probes/flame/row-lab/pair.sh "$PROMPT"
```

The host reads the full prefix in order, then restores the history and
the KV ranges the step writes before each replay. It compares those
buffers and every final coda residual against stock. A mismatch stops
the probe. Each pair uses the same 256 inputs at position 9728 [S],
with a fresh rest followed by an untimed stock step before the pair.
The measurements include planner
and dispatch costs. A positive saving means the candidate took less time.
Reduce both repetitions with `python3 -B probes/flame/row-lab/report.py`.

## Observed populations

The first FL-wide-rows receipt gives the number of tokens selecting each
expert across all NVFP4 visits. The percentiles include unused experts.
Extra wide reads count additional wide tiles for the same visit and
expert. A join is a pair of consecutive wide tiles for the same expert.
All counts below are [M].

| Position | Unused | Median | p90 | p99 | Max | Wide repeats | All repeats | Joins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1593 | 4 | 46 | 139 | 256 | 3109 | 3995 | 1915 |
| 4608 | 1555 | 4 | 46 | 157 | 256 | 3120 | 3967 | 1904 |
| 9728 | 1302 | 5 | 45 | 152 | 256 | 3072 | 3918 | 1866 |

At position 9728 the wide repeats request 13.76 GB of codes and scales
across both projections [E]. The joins can avoid 8.36 GB [E]. Each
weight row block is unique along the output-row axis. Repeated loads of
that block come from additional token tiles.

The first timing run had other CPU activity. Every candidate won when
stock went first and lost when stock went second [M]. Stock took 362 to
374 ms first and 344 to 346 ms second [M]. This order effect motivated
the additional unscored stock step in FL-wide-warm.

## Paired observations

All 24 pairs in the first FL-wide-warm experiment produced the same
checked state [M]. Both
repetitions had other CPU activity. Stock varied from 349 to 468 ms
in the second repetition [M]. Each candidate lost in one order and won
in the other during that repetition. The table shows median savings
per step [M]. Positive saves time.

| Variant | Run 1 AB | Run 1 BA | Run 2 AB | Run 2 BA |
| --- | ---: | ---: | ---: | ---: |
| rows | -0.070 | -0.627 | -36.651 | 61.544 |
| users | -1.233 | -2.588 | -42.235 | 49.009 |
| scale | 9.965 | 9.287 | -20.965 | 57.620 |

The scale variant won all 4 pairs in the first repetition [M].
The coordinator reused the receipt name for a later run. That run's
first repetition saved 8.24 to 9.60 ms across the individual scale
pairs [M]. The second stopped at the rest guard and is excluded. The
table above records the earlier measurements, which the later receipt
replaced.
The shorter follow-up runs only this variant. Each pair still starts
with an unscored stock step. The rest increases to 6 seconds [S].
Use the first full step to test without a long prefill. The coordinator
can also measure position 9728 [S] with the same command.

```sh
bash probes/flame/row-lab/scale.sh "$PROMPT" 0
python3 -B probes/flame/row-lab/report.py probes/results/clean/FL-wide-scale-0
```

At position 0 the median savings in AB and BA order were 5.030 and
9.745 ms, then 9.980 and 9.987 ms [M]. The checked buffers matched
in all 8 comparisons [M]. Both repetitions had other CPU activity.
These results show a consistent direction across orders in the short
follow-up. They do not provide two clean repetitions.

## Smaller NVFP4 and wide MXFP8

The follow-up uses the gated `735547a` engine as the control [S]. Both
arms already share scales for the largest NVFP4 tiles. Each candidate
changes one additional kernel. The NVFP4 candidate uses two adjacent
8-column chains for tiles with 5 to 8 users [S]. The MXFP8 candidate
uses two adjacent 16-column chains for tiles with 9 to 16 users [S].
Each MXFP8 chain has two matrix operations per block. The second chain
reads inputs and codes 16 columns later [S] under the same binary scale.
The host checks for the expected 88 or 8 changed dispatches [S].

Build and check the CPU model [S].

```sh
python3 -B probes/flame/row-lab/check.py
bash probes/flame/row-lab/build.sh next
```

The GPU coordinator runs each position separately with the same model
and prompt. Each pair has its own rest and unscored stock step [S].

```sh
bash probes/flame/row-lab/next.sh "$PROMPT" 0
bash probes/flame/row-lab/next.sh "$PROMPT" 9728
```

Reduce each receipt [S].

```sh
python3 -B probes/flame/row-lab/report.py probes/results/clean/FL-wide-next-0
python3 -B probes/flame/row-lab/report.py probes/results/clean/FL-wide-next-9728
```
