~~~text
id:         E-NVFP4-DOT
track:      T-MODEL
module:     engine/kernels/moe.metal
status:     built
owner:      ix-astra
depends:    none
produces:   reduce work in the NVFP4 expert matrix products
ladder:     L4 [S] numerical prototype. Report reference gaps. No exact-engine claim.
acceptance: Compare greedy ids, visit traces and paired engine decode. Preserve pre-round sum order.
branch:     pk/E-NVFP4-DOT
~~~

## Method

For Q1, Q3 and Q6 [S], read a packed word and extract the same nibble
from each of its 16-bit [S] halves. Their sign, exponent and fraction
bits map to half-precision values scaled by 2^-14 [S]. Widen them and
restore the power of 2 [S] before applying the original block scale.
This keeps the multiplication and summation order. The Swift host drops
the nibble table and binds the remaining scale table once per dispatch.

## Checks

- The GPU regression compared the bits of all 256 [M] weight pairs,
  including signed zeros. Non-input bits were set to expose masking errors.
  The existing 8,890 [M] activation midpoint cases also passed.
- A separate build returned unrounded sums from the old and new expert
  kernels. On the real routed inputs from the 26-token [M] prompt, all
  42,172,416 [M] float words agreed across 1,144 [M] NVFP4 visits.
- The full engine trace after dropping the host table matched the previous
  build byte for byte, including the MXFP8 visits. Both still agreed with
  the CPU next-token choice at 26 of 26 [M] positions on this prompt.

## Paired full decode

Build both revisions with engine/build.sh. Use the official weights and
the prompt from probes/results/clean/engine-decode. The same generated
head table served both. The clock covers 127 [M] steps in a 128-ID [M]
greedy continuation. Each run matched all saved IDs for 1decc5c [S].

| Clean run order on 1decc5c [S] | Old tokens/s [M] | New tokens/s [M] | Old ms/token [M] | New ms/token [M] |
|---|---:|---:|---:|---:|
| Old first | 62.2 | 64.5 | 16.08 | 15.51 |
| New first | 62.5 | 64.5 | 16.00 | 15.50 |

For the token after the timed decode, expert_nvfp4 fell from 4.439 to
3.949 ms [M] across 88 [M] dispatches. The harness flagged another
reverse-order pair for concurrent CPU use. It is excluded from timing.

With the head verification and fused attention from 16cfb44 [S], a
clean paired run improved from 62.3 to 64.6 [M] tokens/s. The same
128 [M] greedy IDs and the full prompt trace matched. Reverse-order
attempts on that build overlapped other compilation and are excluded.

## Integration

The clean paired rebuild on f6172ce [S] included fused attention and norms.
Decode improved from 63.5 to 65.6 [M] tokens/s, or 15.74 to 15.25 [M]
ms per token. Both generated the saved 128 [M] IDs. A separate trace
run matched the full prompt byte for byte. Its CPU contamination excludes
it from timing. The proved activation midpoint code is unchanged.
