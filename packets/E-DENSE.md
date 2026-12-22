~~~text
id:         E-DENSE
track:      T-MODEL
module:     engine/kernels/dense.metal
status:     built
owner:      ix-astra
depends:    none
produces:   speed up dense BF16 projection while preserving the ordered reduction
ladder:     L4 [S] numerical prototype. Report reference gaps. No exact-engine claim.
acceptance: Compare rounded and unrounded rows, saved greedy IDs, full traces and paired decode.
branch:     pk/E-DENSE
~~~

## Outcome

Keep the existing paired raw GEMV. Some variants were faster on an individual
run. The size of the gain varied with run order and did not justify another
dispatch path. No production kernel or arithmetic change is included.

## Method

Use E-NVFP4-DOT on top of 3ec0578 [S] with the verified head table.
Keep all 64 [S] independent accumulator chains and sum them in column order.
Replay the same token positions, restoring the convolution ring before each
candidate and rotating pipeline order. Check final hidden values and IDs.
Use the ordinary CLI for the timed greedy continuation.

The direct comparison used 4 [M] tokens and 10 [M] visits per token covering
local layers, global layers, controllers, routing, and a full unembedding.
Each of 7 [M] candidates agreed on 555,578 [M] float words before rounding
and the same number after rounding. The comparison includes native BF16
loads, two-row groups, separate row accumulators, a SIMD barrier, fixed
loop counts, uniform activation reads and explicit tiling.

## Timings

Clean ixprobe runs, same prompt and checkpoint. All 128 [M] greedy IDs
matched for each of these variants. Decode times cover 127 [M] steps.
The matrix widths in this revision are 2,304 and 4,608 [S].

| Variant | Tokens/s [M] | Wall ms per token [M] |
|---|---:|---:|
| Current paired raw | 64.2 [M] | 15.57 [M] |
| Explicit inner tiles of 12 [S] | 64.1 [M] | 15.60 [M] |
| Narrower row offsets and a SIMD barrier | 64.5 [M] | 15.50 [M] |
| Fixed column counts with unroll factor 6 [S] | 64.6 [M] | 15.49 [M] |
| Same fixed counts in the reverse sweep | 64.2 [M] | 15.57 [M] |

In a separate clean controller replay over 12 [M] positions, expanding
the group from 32 to 64 [S] lanes raised median time in the down
projections from 0.3383 to 1.1164 ms [M]. The smaller registers per lane
did not offset the wider reduction. Unrolling the original width by
18 [S] reduced that stage to 0.3180 ms [M] in that replay, too little to
establish a repeatable full-engine gain.

## Reverse-order check

In the final clean reverse pair the fixed loop ran at 63.9 tokens/s
(15.65 ms) [M]. The existing paired kernel reached 64.6 tokens/s
(15.47 ms) [M]. All 128 greedy IDs [M] matched in both runs. The
fixed-loop trace for 26 prompt tokens matched all 70,606,952 bytes
[M] in the saved engine trace. That trace capture carried an unrelated
CPU load flag, so its wall time is excluded. The experiment does not
establish equivalence to C-mode.
