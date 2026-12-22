~~~text
id:         E-FULL-STEP
track:      T-MODEL
module:     engine/Engine.swift output selection
status:     built
owner:      ix-astra
depends:    E-STEP-SCREEN
produces:   Measure when an exact dense output matrix is faster than a shared interval screen
ladder:     L4 [S] measured. The exact output must keep every chain, rounding boundary and tie break.
acceptance: Compare raw logits and row tails with scalar gemv. Test ties, selected ids, state and adaptive generation against the current screen. Require a measured improvement before switching any width.
branch:     pk/E-FULL-STEP
~~~

## Selection

For a full verification step, score 8 output heads at a time [S].
The dense kernel reads each weight tile once. It uses the same chains,
within-chain FMAs and final fold as the scalar output head. Use it
for 4 to 8 active heads [S], or 2 to 8 [S] when there is no packed
table. Smaller groups keep the original path. For a partial range of
requested heads, keep the original path as well. Starting the tiles
at zero ensures that all padded reads fit in the allocated scratch
range. Each later tile uses its own token offset.

Use the existing 16-row kernel on the first 200048 rows [S] and
the scalar kernel on the remaining 10 [S]. Both write raw scores
without a BF16 round [S]. Reduce independently for each token and
publish the results in token order. The last token remains the next
input. There are no new buffers or changes to the table layout.

## Checks

- With no table the full scalar path is an independent oracle. All
  scratch bytes, including logits, partial maxima and padding, matched
  across the tested short steps and across group boundaries. Both
  engines also matched on keys, values, convolution history, the token
  buffer and all generated ids.
- With a table the old screen leaves the dense logits and partial
  maxima unused. Compare all other scratch bytes and persistent state.
  On an 8-token chat step [S], 12803712 raw logits [M] over the
  complete run fell inside the old interval endpoints. The short
  controls covered every width from 2 through 8 [S], including a
  final group too small for the matrix dispatch.
- The Metal checks matched 34312 results and 17193178 padding words [M].
  The new cases test the final row, equal logits spanning the tail,
  a tie across partial maxima, the lower-id rule and guarded output
  positions. The full-head fallback picked the same ids.
- Neural drafting on the short, code and chat prompts matched all
  384 continuation ids [M] against the plain decoder. The 151-token
  chat prompt [S] left the same 36774916 state bytes [M].

## Timing

Compare to 773dbbf [S]. Alternate the order of the two engines on
each complete chunk, dropping the first 2 pairs [S]. Use the first
64 tokens [S] per input for short steps and the full input for larger
ones. The paired saving is the median difference in GPU time. All
times are milliseconds [M]. Saved runs with prefix `ixperf-ff1` [S]
use a single tile. Runs with prefix `ixperf-ff2` [S] add the loop
over successive tiles with the same dispatch for the first tile.

| Input | Table | Tokens [S] | Old GPU [M] | New GPU [M] | Paired saving [M] |
|---|---|---:|---:|---:|---:|
| Prose | On | 4 | 27.155 | 26.871 | 0.376 |
| Code | On | 5 | 30.688 | 29.713 | 0.967 |
| Chat | On | 6 | 33.893 | 32.418 | 1.561 |
| Prose | On | 7 | 37.534 | 34.931 | 2.388 |
| Chat | On | 8 | 38.532 | 37.220 | 1.300 |
| Code | On | 8 | 38.137 | 36.711 | 1.610 |
| Code | On | 9 | 59.558 | 57.908 | 1.865 |
| Prose | On | 12 | 68.638 | 66.766 | 1.914 |
| Chat | On | 16 | 78.377 | 75.478 | 2.249 |
| Code | Off | 2 | 22.298 | 20.557 | 1.698 |
| Prose | Off | 4 | 32.979 | 27.486 | 5.476 |
| Chat | Off | 8 | 49.479 | 37.003 | 12.576 |
| Chat | Off | 29 | 153.575 | 108.139 | 44.718 |

On chat, copy drafting gave 138.5 to 141.7 tokens/s [M] in a clean
trial. Neural drafting gave 141.6 to 141.3 on chat and 65.5 to 64.3
tokens/s [M] on the short prompt. Those are individual runs with an
adaptive schedule. They do not show a general neural throughput gain.
