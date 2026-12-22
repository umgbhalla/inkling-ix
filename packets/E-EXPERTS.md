~~~text
id:         E-EXPERTS
track:      T-MODEL
module:     engine/kernels/moe.metal
status:     built
owner:      ix-astra
depends:    engine at a2f0361 [S]
produces:   Parallel router and matching dispatch for the full engine
ladder:     L4 [S] measured engine. No claim of C-mode parity.
acceptance: Match saved greedy IDs, compare visit traces, measure paired decode.
branch:     pk/E-EXPERTS
~~~

The shared engine now provides both expert formats and the dense kernel.
This packet replaces the serial router in L23-L25 [S]. Each lane compares
its candidates in ascending ID order, then a SIMD minimum breaks ties.
Only the winning lane retires its candidate. The normalization sum uses
the same probabilities and addition order as the serial loop.

## Verification

The paired builds use engine/build.sh at a2f0361 [S] with only the router
and its dispatch changed. The prompt is the 26-token [S] input recorded
in probes/results/clean/engine-decode/run-1.meta at that commit.

Under the shared ixprobe GPU lease with the official checkpoint, both
orders generated all 128 [M] saved IDs. Each decode timed 127 [M] steps.
A run concurrent with a build was excluded from timing.

| Run order | Serial tokens/s [M] | SIMD tokens/s [M] | Serial ms/token [M] | SIMD ms/token [M] |
|---|---:|---:|---:|---:|
| SIMD then serial | 32.4 | 39.0 | 30.89 | 25.64 |
| Serial then SIMD | 32.3 | 39.0 | 30.95 | 25.67 |

Profile mode measured the next token's routing stage at 5.531 ms [M]
and 0.364 ms [M], respectively, across 48 [M] calls. The trace matched
byte for byte over 1,248 [M] visits, including all 9,984 [M] expert IDs
and weights. Direct old/new kernel comparisons also matched on 128 [M]
cases including cross-lane ties and non-finite scores.

The baseline engine and the CPU reference picked the same next token at
25 of 26 [M] prompt positions. The route change preserves that gap.
