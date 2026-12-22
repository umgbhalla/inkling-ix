# Expert cost in short Instruct verification steps

**Keep the existing split kernel.** None of the four scratch variants [S]
saved the required 5% of complete check time [S]. The best paired result at
width 8 [S] saved 1.68% wall time and 0.66% GPU time [M]. It lost 0.56% wall
time at width 4 [M]. This study provides no measured improvement in live
generation speed.

These are L4 comparisons [S] against the Metal engine at `2e31212` [S].
One request uses the published Instruct target with the Red Hat feature
captures enabled. It replays known greedy outputs from the raw HumanEval
prefixes for problems 0 and 2 [S]. These had 136 and 91 input tokens [M].
A check includes the already known anchor. The drafter network is idle.
A width of 8 [S] checks 7 proposals for one request [S].

## Clean timing

All timing cells are measured [M] in milliseconds. Values in parentheses
are observed minima and maxima. Widths are settings [S]. Prepare includes
CPU encoding and filling the anchor and candidate IDs. It is already inside
wall time. The command-buffer GPU interval is also inside wall time.

| Width | Calls | Wall per check | GPU per check | Prepare | Wall per input | GPU per input |
|---|---|---|---|---|---|---|
| 2 | 6 | 21.25 (20.60-22.22) | 20.05 (19.35-20.46) | 0.92 | 10.62 | 10.03 |
| 4 | 12 | 26.08 (25.31-27.49) | 24.52 (23.92-25.21) | 1.15 | 6.52 | 6.13 |
| 8 | 12 | 35.18 (33.52-41.28) | 32.99 (31.96-33.48) | 1.47 | 4.40 | 4.12 |

The median wall time outside the GPU interval was 1.20, 1.44 and 2.08 ms
[M] respectively. It includes preparation and wake-up. It cannot be equated
to avoidable GPU idle time. At perfect acceptance with zero drafting cost,
dividing width by the median complete check gives 94.1, 153.4 and 227.4
tok/s [E] for these fixed steps. These ratios omit prefill, the acceptance
decision, any rollback and real drafter time.

## Which part grows

Each row is the mean of separate timestamp profiles on both prefixes [M].
Report the union of recorded intervals, counting each instant once. Splitting
the encoders changes scheduling and adds gaps. The clean timings above use
the normal buffer barriers. All stage times are milliseconds per check [M].
The attention column includes history and any work in the same encoder.
The last column combines controllers, residuals, normalization, embedding
and the expert sum.

| Width [S] | Union | Expert up | Expert down | Dense | Head | Attention and history | Route and pack | Other |
|---|---|---|---|---|---|---|---|---|
| 2 | 20.27 | 4.27 | 2.34 | 6.38 | 1.05 | 2.65 | 1.69 | 1.90 |
| 4 | 24.86 | 6.68 | 3.57 | 6.28 | 1.94 | 2.66 | 1.75 | 1.99 |
| 8 | 33.11 | 11.65 | 6.08 | 6.42 | 2.03 | 2.85 | 1.82 | 2.27 |

Moving from 4 to 8 inputs [S] added 8.25 ms to the instrumented union [M].
Expert projections explain 7.48 ms of that change, or 90.6% [M].
They accounted for 41.2% and 53.5% of sampled work [M]. At width 8 [S],
NVFP4 experts took 15.11 ms and MXFP8 took 2.62 ms [M].
A 5% wall reduction requires about 1.76 ms per such check [E].

## Reuse and the bandwidth question

Every input selects 8 distinct experts on each of 48 visits [S]. In the
table below, assignments count selections per visit. The next column counts
distinct experts per visit. A job is one expert tile. The last column counts
how often the same token retained the expert it used on the preceding pass
through the same layer. All values other than width are measured [M].

| Width [S] | Assignments | Distinct | Uses per distinct expert | Single-user jobs | Same-token reuse across passes |
|---|---|---|---|---|---|
| 2 | 16 | 11.63 | 1.38 | 62.4% | 66.4-66.7% |
| 4 | 32 | 18.26 | 1.75 | 57.2% | 66.1-71.0% |
| 8 | 64 | 26.86 | 2.38 | 45.8% | 63.9-64.7% |

The earlier Hyperion controls in
`inkling-ix-perf/hyperion-evidence-df804da/controls.csv` measured a
median large-buffer stream of 481.64 GB/s and a scalar FMA control of
5.745 TFLOP/s [S]. The evidence folder includes the relevant calibration
rows. Apply those rates to the observed routes, counting codes, scale
blocks and per-expert outer maxima. Estimate one fetch per distinct expert
on each visit. The second payload column instead counts the extra split
tiles. The dot-product estimate counts two operations per multiply-add [S]
and omits unpacking. The optimistic time takes the larger of the first
payload time and dot time. None of these rates is a physical DRAM counter.

| Width [S] | Payload GB [E] | With splits GB [E] | Read ms [E] | Dot ms [E] | Optimistic ms [E] | Expert ms [M] |
|---|---|---|---|---|---|---|
| 2 | 2.66 | 2.66 | 5.52 | 2.13 | 5.52 | 6.60 |
| 4 | 4.22 | 4.22 | 8.75 | 4.26 | 8.75 | 10.25 |
| 8 | 6.25 | 7.11 | 12.98 | 8.52 | 12.98 | 17.73 |

At width 8 [S], counting an extra full fetch for each split gives 14.77 ms
[E]. Real traffic can be lower when cache lines survive, or higher when
requests repeat and activations contribute. The evidence supports a mix
of data movement and per-user execution cost [E]. It cannot distinguish
physical bandwidth saturation, memory latency and occupancy. No hardware
limiter counters were collected for this probe.

## Controlled changes

Each entry is the median percentage of full wall time saved against the
stock check in the same repetition [M]. Negative values mean a slowdown.
Pairing before taking the median matters when the CPU or GPU clock changes.

| Variant | Width 2 [S] | Width 4 [S] | Width 8 [S] |
|---|---|---|---|
| Move the power of two into the scale | +0.17 | -0.56 | +1.68 |
| Use ordered SIMD shuffles for the reduction | -2.53 | -1.64 | -2.74 |
| Split dispatches by exact user count | +0.59 | -3.78 | -2.14 |
| Exact user count plus scale change | +1.02 | -2.23 | -3.38 |

In the widest group a baseline encode lasted 7.96 ms [M]. All clean
pairs stay in the primary result. Omitting only that matched repetition
would leave a 0.53% saving for the scale change [E]. The range across
median savings in the four widest runs was -0.66% to +3.22% [M].
There is no reliable reason to adopt the change.

## Correctness and scope

* The CPU scale test compared 20,971,520 cases with zero bit differences
  [M], including signed zero. It used actual scale parameters and every
  possible scale byte and signed weight code.
* On Metal, 1,152 per-visit comparisons [M] matched the stock routing IDs,
  gates, up outputs and down outputs. Independent warm and post-run checks
  matched the verifier state and captured features. Each of 780 greedy
  picks in 150 clean timed calls [M] matched the archived plain IDs.
  These are repeated checks of fixed prefixes, not independent samples.
* The harness excluded a run for other CPU activity. The first narrow-head
  timestamp run stopped at the counter validity check after the gather
  stage. Its partial output is retained. The supplemental profile groups
  the conditional gather and fallback with the final pick, retaining the
  buffer barriers and the timestamp validity check. The timing binary and
  measured variants did not change. The compiler also warned about
  `zS` in the unmodified `stream.metal`. This study did not change that code.
* These comparisons establish agreement on the tested data. No upstream
  parity, sustained-load performance, general proof or quality score follows.

[Method and reproduction](README.md) and [research review](RESEARCH.md)
explain the controls and give the separate offline draft estimates. The
sibling evidence directory is `inkling-ix-perf/drafters/narrow`. It contains
the raw timestamps and routes, every trial command, excluded attempts,
hashes, paired times and offline replay inputs.
