# NVFP4 expert block probe

**Reject both layouts.** The best width 8 result saved 0.323 to 0.342 ms [M].
Width 4 and single-token decoding both regressed [M]. The required savings
were at least 2.8 ms at width 8 and 0.95 ms at width 4 in each order,
with at most 3% slowdown on one token [S]. No engine change follows.

## Results

All figures below are measured [M] in ms of GPU time across the NVFP4 visits.
A is the engine and B is the block kernel. Savings are medians of paired
A minus B times within each order. The arm medians pool both orders.

| Width | Rows/thread | A | B | AB saved | BA saved | Run GPU ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 15.206 | 16.466 | -1.294 | -1.314 | 348.3 |
| 8 | 2 | 15.243 | 14.916 | +0.342 | +0.323 | 327.5 |
| 4 | 1 | 8.855 | 9.397 | -0.542 | -0.649 | 213.2 |
| 4 | 2 | 8.944 | 9.865 | -0.922 | -0.928 | 220.2 |
| 1 | 1 | 3.801 | 4.089 | -0.281 | -0.300 | 108.7 |
| 1 | 2 | 3.771 | 4.407 | -0.613 | -0.626 | 105.5 |

Each configuration has one clean harness receipt and eight measured pairs,
four per order, after a warm load and two discarded pairs [M]. See
`probes/results/clean/MK-block-<width>-<rows>/run-1.{out,meta}`.
The per-run GPU budget was 700 ms [S].

## Why the read control overestimated the savings

The fixed control in `MK-expert-read-fixed` streamed the distinct weights
and scale bytes into a checksum. At width 8 it took 10.878 and 10.974 ms
against 15.264 and 15.275 ms for the engine [M]. The roughly 4.4 ms gap [E]
assumes the useful work can fit under the cost of streaming the weights.

| Width [M] | Engine tiles [M] | Block jobs [M] | Routed users across visits [S] | User-row block dots [S] |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1355 | 1184 | 2816 | 1401421824 |
| 4 | 811 | 811 | 1408 | 700710912 |
| 1 | 352 | 352 | 352 | 175177728 |

At width 8 the new grouping removes 171 repeated tiles [M]. Logical
weight and scale traffic falls from 6.069 to 5.303 GB [M, fixed control].
At width 4 both arms already read 3.632 GB [M]. The block kernel still
unpacks each packed weight block and looks up its scale. Users share that
decode, but each needs activation loads, half products, a scale product,
an FP32 accumulation and a final reduction and store. The dot count is
`width * 8 * 44 * 2304 * (2304 + 1152) / 16` [S]. Removing repeated reads
does not remove those dots.

Even the fastest width 8 kernel took about 4.0 ms longer than the checksum
control [E, separate runs]. This is consistent with the extra decode and
per-user work consuming most of the apparent headroom. The timings do
not isolate instruction costs, dispatch overhead, register pressure or
memory stalls. No hardware counter attribution was attempted.

## Scope and checks

- Both arms use the same Instruct checkpoint weights and recorded routes
  for both expert projections across 44 visits [S]. Width 1 reuses the
  first token of the width 8 trace [S]. Its baseline is `expert_nvfp4`.
  Wider baselines reuse the read probe's indirect tile dispatches.
  The candidate dispatches one grid per nonempty exact user count, with
  one job per distinct expert per visit and projection.
- The host generates corresponding synthetic activations in both formats.
  It writes dequantized floats to the baseline's `xq` and `actq`, and
  transposed doubled half codes, block scales and peaks to the candidate.
  Checkpoint scale bytes bind at index 1 and activation floats at index 9 [S].
  Both job plans are prepared ahead of time. Timing excludes routing,
  planning, input quantization and SwiGLU. The down input is independent
  of the up output. These are isolated kernel times.
- Within each 16-column block [S], each half subtotal is bounded by
  `8 * 12 * 12 = 1152` [S]. The final add widens to FP32. The kernel
  applies the scale product in an explicit FMA, sums 8 fixed chains [S],
  then applies both peaks and compensates for the doubled codes.
- All six runs passed [M]. The code test checks self-dots for all 16
  nibbles including magnitude 0.5 [S]. Squaring does not test sign independently.
  For the first routed expert of layer 0, both projections and both layouts
  matched singleton output bytes across 1 through 8 users in rotated slots [M].
  Final timed buffers also passed finite and nonzero checks. This establishes
  consistency for the tested users. The new sum order differs from the
  engine and no engine bit equivalence or model quality claim follows.

## Reproduction

From the repository root, with the Instruct metallib and model available,
build with `bash probes/megakernel/ix-astra/block/build.sh`.
The GPU operator ran the following harness commands [S].

```sh
for n in 8 4 1; do
  for r in 1 2; do
    probes/harness/ixprobe MK-block-$n-$r --repeat 1 --timeout 60 --lease gpu,mem -- \
      probes/megakernel/ix-astra/block/build/block "$n" "$r"
  done
done
```
