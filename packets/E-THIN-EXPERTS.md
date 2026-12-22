~~~text
id:         E-THIN-EXPERTS
track:      T-MODEL
module:     engine/kernels/moe.metal
status:     built
owner:      ix-astra
depends:    none
produces:   Reduce repeated reads and operations for sparsely used expert tiles
ladder:     L4 [S] measured performance with bitwise equality against current Metal kernels.
acceptance: Measure narrow shapes and whole steps against the same build. Compare every output and model state bit, preserve both formats and all reduction orders. Retain stock on a regression.
branch:     pk/E-THIN-EXPERTS
~~~

## Why

The planner assigns up to 2 or 4 users [S] to a thin expert tile and
pads the rest by repeating the last user. The former kernel computed
the repeated output too. It discarded that extra result after the
reduction. Select the actual user count once per threadgroup. Keep
the chain order, decoding, rounding, threadgroup size and output ids.

## Checks

- `verify.swift` matched 20195 result words and 14044377 guard words
  [M] on the new library. It exercises both formats, all planner widths,
  raw dense scores, rounding ties and forced head fallback.
- Replayed the second 8-token group [S] of the saved trace with real
  NVFP4 weights and deterministic inputs. Among the thin tiles, 589
  had one user, 268 had two, 130 had three and 80 had four [M].
  All 8455680 outputs matched [M]. Median GPU time for those expert
  dispatches fell from 24.36 to 15.94 ms [M]. Both tested widths and
  both expert formats matched the original outputs. The MXFP8 timing
  overlapped other CPU work and is excluded.
- With the engine at 3b7eaed [S], `steps.swift` matched all complete
  8-token chunks [S] from chat, code and prose in both orders. That is
  18, 20 and 20 chunks [M] respectively. Every token's output head ran.
  The comparison includes all scratch bytes, key and value caches, conv
  history, generated ids and the next token after each chunk.

Clean paired measurements on the first 64 chat tokens [S]. The first
2 chunks [S] warmed each engine. The next 6 [M] were timed. The saved
runs are `ixperf-pair-small-count-chat64-ab` and
`ixperf-pair-small-count-chat64-ba`. GPU clocks varied, so the paired
saving is the median of same-input differences.

| Library order | Original median ms [M] | Changed median ms [M] | Paired saving ms [M] |
|---|---:|---:|---:|
| Original first | 57.937 | 51.405 | 6.914 |
| Changed first | 55.144 | 49.403 | 5.753 |

The full chat run with the changed library first gave 55.078 to
49.204 ms [M] over 16 timed pairs [M]. The other long runs are used
only for equality because of clock drift and overlapping CPU work.
