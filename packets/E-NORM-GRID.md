~~~text
id:         E-NORM-GRID
track:      T-MODEL
module:     Engine.norm and Engine.control with stream.metal normalization kernels
status:     built
owner:      ix-astra
depends:    E-MOE-GRID
produces:   Reuse the token grid for RMS and paired controller normalization
ladder:     L4 [S] measured. Retain the original lane, accumulation, rounding and token order.
acceptance: Preserve per-token sums, hidden states, state buffers and picks. Compare encoding and GPU time on verification steps and prompts.
branch:     pk/E-NORM-GRID
~~~

## Dispatch

Use the token axis of the existing MoE grid helper for RMS normalization
and the pair normalization before a controller. Every token still gets
one group of 256 threads [S] with the existing SIMD reductions and final
rounding. Input, message and output advance by the token stride. The
RMS weight stays fixed. The previous entry points still serve scalar
calls and the drafter.

## Measurements

The baseline is 76eeb0d [S]. Use the same host and two libraries with
the same head setting. The CPU probe encodes without submitting. The
table reports median paired CPU savings over 10 samples [M] per width
in each library order. The second run reverses the widths as well.

| Tokens [S] | Original first, ms saved [M] | Changed first, ms saved [M] |
|---:|---:|---:|
| 2 | 0.044 | -0.036 |
| 8 | 0.596 | 0.299 |
| 16 | 1.291 | 1.693 |
| 29 | 2.435 | 2.701 |
| 32 | 2.180 | 2.193 |
| 64 | 3.070 | 5.663 |
| 128 | 7.791 | 13.171 |
| 256 | 22.879 | 17.202 |

Submitted verification at width 29 [S] saved 3.902 and 2.208 ms wall
per step [M] across 3 pairs per order [M]. At prompt width 32 [S] the
paired wall savings were 3.800 and 2.730 ms over 12 pairs per order [M].
Timings at width 2 [S] were mixed. GPU time can rise. At width 32 [S]
it rose by 1.273 ms in one order and fell by 0.645 ms in the other [M].

The CLI tests on 480 and 1,208 tokens [M] gave mixed results. On the
longer prompt the baseline and new path took 2.75 and 3.67 seconds [M]
in that order. In reverse order the new path and baseline took 2.90 and
3.67 seconds [M]. The second process was slower in both orders. These
results support lower CPU encoding cost, without a general claim about
pipelined throughput. Samples are in `ixperf-encode-norm-order*`,
`ixperf-pcheck-ng-*` and `ixperf-pf-norm2-*` under the clean results.

## Checks

The paired engine matched all states on full and partial chunks through
the local ring wrap, including 1,510 prompt positions [M]. Separate
binaries matched 244,589,572 saved state bytes [M]. Neural drafting on
chat and the short prompt and copy drafting on code matched all 384
reference IDs [M]. The CPU probe used the same implementation as
3a4448a [S] before the final sample-count label change.
