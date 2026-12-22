~~~text
id:         E-DENSE-MID
track:      T-MODEL
module:     engine/kernels/dense.metal and Engine.gemv
status:     built
owner:      ix-astra
depends:    E-THIN-DENSE
produces:   Reduce dense projection time above the short-step boundary
ladder:     L4 [S] measured. Keep the existing per-tile chains, input order and rounding boundaries.
acceptance: Compare all padded values, unrounded and rounded outputs, and larger prompt state against the prior kernels. Measure full verification steps, prefill, and single-token behavior.
branch:     pk/E-DENSE-MID
~~~

## Dense projections

For more than 8 [S] tokens the old projection ran all 16 [S] accumulation
chains in one SIMD group. Assign each chain to a separate group and reuse
the weights across 16 [S] tokens. Each output tile adds the chains in the
original order. The column stride, final rounding and writes to the padded
tail are unchanged. A short step still masks unused tokens. The host keeps
the previous path for old libraries and limits below 512 threads [S].

## Measurements

Paired engine runs used the same host and head table with libraries from
ab48435 [S] and this change. The host selects the old path for the first
library. Times below are medians from clean `ixprobe` runs. The last
columns give the median of the paired changes. Negative means faster.

| Mode | Width [S] | Pairs [M] | Old GPU ms [M] | New GPU ms [M] | GPU change ms [M] | Wall change ms [M] |
|---|---:|---:|---:|---:|---:|---:|
| Verification | 1 | 62 | 16.148 | 16.319 | +0.021 | -0.099 |
| Verification | 8 | 6 | 37.752 | 37.537 | -0.142 | -1.312 |
| Verification | 9 | 5 | 58.243 | 39.603 | -18.563 | -18.945 |
| Verification | 16 | 8 | 73.293 | 57.212 | -15.957 | -16.040 |
| Verification | 29 | 3 | 108.010 | 92.138 | -15.872 | -16.038 |
| Prompt | 32 | 12 | 110.236 | 94.093 | -15.110 | -16.500 |
| Prompt | 64 | 5 | 205.583 | 196.632 | -10.561 | -13.908 |
| Prompt | 128 | 7 | 352.940 | 344.626 | -5.172 | +462.902 |
| Prompt | 256 | 3 | 611.233 | 600.458 | -10.443 | +286.307 |

Use the step probe in 6960adf [S]. Verification uses chat at widths 1,
9 and 29 [S] and code at widths 8 and 16 [S]. The prompts repeat code
or chat to reach 480, 1208 or 1510 tokens [M]. Prompt timings exclude
the final head. In `probes/results/clean/ixperf-pcheck-dm-*`, `ba`
puts the candidate first. Extra reversed runs at widths 9, 16 and 29
[S] saved 18.645, 18.114 and 16.487 ms GPU [M]. Long chunks had large
waits alternating between engines. At width 128 [S] reversing the order
gave a wall change of -279.596 ms [M]. No long-prompt wall or general
decode speed claim follows from these samples.

An isolated replay matched 4,187,136 raw outputs across 168 large
matrices [M]. GPU time fell from 5.611 to 2.735 ms [M]. Smaller
projections also matched. See the `ixperf-dense16-*-again` runs.

## Checks

The synthetic probe compared both tile widths with the prior kernels,
with and without rounding, at token counts 9, 16, 17, 31 and 32 [S].
All 105,992 results and 22,851,802 padding words matched [M].
The paired engine also matched across the local cache wrap and a
230-token tail [M]. Separate binaries matched 244,589,572 state bytes
on 1,208 inputs [M] and 9,676,800 neural hidden bytes [M] on chat.
Copy and neural drafting each matched all 384 plain continuation IDs
across the short reference, chat and code inputs [M].
