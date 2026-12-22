~~~text
id:         E-THIN-DENSE
track:      T-MODEL
module:     engine/kernels/dense.metal and Engine.gemv
status:     built
owner:      ix-astra
depends:    E-THIN-EXPERTS
produces:   Measure and improve small-batch dense matrix steps without changing accumulation
ladder:     L4 [S] measured performance. Preserve all FMA and final fold orders.
acceptance: Check the three model widths and boundary token counts against the reference. Measure GPU and end-to-end verification time. Keep a faster variant only if the order and all results match.
branch:     pk/E-THIN-DENSE
~~~

## Computation

For steps of 2 through 8 tokens [S], a threadgroup computes 16 rows
[S]. Give each SIMD group one of the 16 original dense chains [S].
It starts at the same column and visits the same blocks in the same
order. Keep the 2 adjacent results per lane [S] in shared memory.
After the barrier, the first 2 groups [S] add the partials in ascending
chain order. Round only at the original output boundary. Inactive
tokens use the existing padded input tile and never write a result.

Keep the lane kernel for the 24-row sink [S], libraries without the
new entry point, and pipelines that cannot dispatch 512 threads [S].
The single-token and large prompt dispatches stay unchanged.

## Checks

- The CPU comparisons in `probes/chunk-mm/verify.swift` matched all
  33923 results and 17192825 padding words [M]. The dense cases cover
  widths 2304, 3072 and 4608 [S], every short step size, raw values
  and rounded values. The previous lane kernels still run in the test.
- The paired engine probe matched after every complete chunk of the
  first 64 inputs [S] with the output head on every token. It checks
  scratch, both caches, convolution history, generated ids and the
  last token. Chat covers widths 2, 5 and 8 [S], code covers 3, 6 and
  8 [S], prose covers 4 and 7 [S]. Both library orders passed. Short
  tails are omitted by the probe.
- With a chunk limit of 8 [S], both binaries produced the same
  19670020 state bytes [M] after the 26-token prompt [S] and matched
  all 128 reference continuation ids [M]. That run overlapped other
  CPU work. It supplies equality evidence only.

## Timing

Compare with f267ecd [S] using `probes/chunk-mm/steps.swift`. Alternate
the dispatch order and omit the first 2 chunks [S] per library. Each
row below contains 6 timed pairs [M]. Savings are medians of within-pair
GPU differences. All times are milliseconds [M].

| Input, first library | Old GPU [M] | New GPU [M] | Paired saving [M] | Old wall [M] | New wall [M] |
|---|---:|---:|---:|---:|---:|
| Chat, old | 49.435 | 40.922 | 8.661 | 65.134 | 57.566 |
| Chat, new | 49.350 | 40.926 | 8.558 | 63.395 | 54.975 |
| Code, old | 48.966 | 40.518 | 8.481 | 64.620 | 55.417 |
| Code, new | 49.079 | 40.434 | 8.499 | 65.204 | 54.762 |

The kernel saved 0.231 to 0.236 ms at width 2 [M], 0.240 ms at width
4 [M] and 8.726 ms at width 5 [M] in the saved short-step runs.
The table uses the same Metal binary before adding the Swift pipeline
capacity check. After that check, chat with the old library first
saved 8.515 ms [M] and code with the new library first saved 8.585 ms
[M]. The other orders in that repeat overlapped CPU work and are
excluded. See the clean `ixperf-pair-m16*` and `ixperf-pair-dg-*` runs.
