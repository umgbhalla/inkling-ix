~~~text
id:         E-LONG-GRID
track:      T-MODEL
module:     engine prompt attention
status:     built
owner:      ix-astra
depends:    E-ATTN-GRID
produces:   Launch only active KV groups for long prompt chunks.
ladder:     Preserve existing attention operation order. Check GPU bits [M].
acceptance: Check the routing boundary and older libraries. Compare scores, hidden states, cache state, token IDs and paired long prompts. Keep short steps unchanged.
branch:     pk/E-LONG-GRID
~~~

## Decision

Use the compact dispatch only for chunks of at least 128 [S] actual tokens.
This is the smallest tested large width with a repeatable improvement in the
first paired prompt comparison. A short tail uses its own width. The query
stage still launches one group per query head. Decoding and draft steps of
up to 29 [S] tokens use their previous paths.

A token has 24 [S] query heads and 8 [S] KV heads. Each active group computes
the same triplet of query heads in both specializations. In the old grid,
16 [S] groups per token return immediately. The compact kernel removes these
groups by changing the quotient and remainder used to get the token and KV
head. Distinct entry points let an old host keep its original pitch and a new
host use an old library. Both versions use the same kernel body.

## Checks on the target Mac

Baseline `8bee834` [S], official Mini Base checkpoint, head table enabled,
Mac16,6 [M] and macOS build 25F84 [M]. The source and proof checks run
offline. No reference engine or proof checker runs during inference.

- The [grid proof and probe](../probes/chunk-mm/compact/README.md) cover
  index ownership and the minimum number of groups under the fixed work
  assignment. Metal compilation and arithmetic are still tested.
- The updated [grid test](../engine/tests/attention_grid.swift) checked every
  allowed chunk width. The compact and legacy libraries each matched single
  steps for 128 [M] positions starting at 1,276 [M] through ring wrap, plus
  a continuation. The short cases include positions near 8,192 [S].
- An initial test wrongly expected all serial history slots to be written by a
  long chunk. The [save path](../engine/Engine.swift) writes its final 4 [S]
  convolution inputs. We checked those against serial execution and required
  every other history byte to remain zero in the fresh long fixture. Short
  fixtures still compare every history byte with the serial ring.
- Paired [engine steps](../probes/chunk-mm/steps.swift) compared every scratch,
  key, value, history, generated ID and token byte against the old library.
  The instrumented tests run separately from full prompt measurements.
  A CLI replay over the first 1,549 [M] tokens of the baseline README
  matched all 267,559,940 [M] state bytes after the prompt.

## Timing

GPU deltas below are paired medians of compact minus old in ms per full
chunk, normalized for run order. We used token IDs `(97 + 593*i) % 200058`
[S]. Each row had 4 [M] timed pairs after warm-up. The last partial chunk
ran for correctness only. A positive change at the short width reflects
noise on the same dispatch layout.

| Chunk tokens | Prompt tokens | Paired delta | Run |
|---:|---:|---:|---|
| 127 [S] | 776 [M] | +0.752 [M] | ixg-w127 |
| 128 [S] | 781 [M] | -1.272 [M] | ixg-w128 |
| 129 [S] | 787 [M] | -2.303 [M] | ixg-w129 |
| 256 [S] | 1,549 [M] | -3.358 [M] | ixg-w256 |

The isolated kernel took 8.33% to 10.20% [M] less GPU time for 128 [S]
queries at the tested long local and global positions. This fraction applies
only to the attention kernel. Whole-prompt wall time varied in both directions
on real text. The [raw comparisons](../probes/chunk-mm/compact/results.txt)
include slow runs. No stable overall speedup or improvement to single-token
decode is claimed.
