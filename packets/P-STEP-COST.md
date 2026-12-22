~~~text
id:         P-STEP-COST
track:      T-HW
module:     probes/chunk-mm/steps.swift
status:     built
owner:      ix-astra
depends:    P-THIN-STEPS
produces:   Measure each short verification step without a paired reference or interpolation
ladder:     L4 [S] measured on real inputs. No engine changes.
acceptance: Support a single token and one-library timing. Keep paired comparisons. Measure GPU and wall costs for each step size from 1 through 8 [S] with all heads active.
branch:     pk/P-STEP-COST
~~~

## Direct costs

Compile `probes/chunk-mm/steps.swift` with the engine sources
`Weights.swift`, `Profile.swift`, `Engine.swift` and `Draft.swift`.
Run under `ixprobe` with the GPU and memory leases. Pass the model,
input ids, width and one library to measure a single engine. A second
library enables the existing paired checks and timing. Both modes
run a greedy output head for every input.

The table is one clean sweep of revision 0e9ba72 [S] on the first
64 chat tokens [S]. The measured order was 7, 4, 6, 3, 5, 2, 8, 1 [M].
Skip the first 2 complete steps [S] at each width and any final
incomplete step. GPU time comes from the command buffer. Wall time
includes encoding, commit and waiting for completion. It excludes
model setup, drafting, token acceptance and CPU state comparison.
These are per-step medians. Ordinary decode can overlap successive
steps, so its throughput needs a separate measurement.

| Tokens per step [S] | Timed steps [M] | GPU ms [M] | Wall ms [M] |
|---:|---:|---:|---:|
| 1 | 62 | 15.536 | 21.749 |
| 2 | 30 | 20.161 | 29.795 |
| 3 | 19 | 23.926 | 34.727 |
| 4 | 14 | 27.570 | 39.149 |
| 5 | 10 | 31.194 | 43.972 |
| 6 | 8 | 34.523 | 46.551 |
| 7 | 7 | 39.732 | 53.147 |
| 8 | 6 | 40.732 | 56.524 |

See `probes/results/clean/ixperf-cost-reverse-w*` for individual
samples. Clocks vary even in clean runs. A separate run at width
4 [S] took 30.940 ms GPU and 42.726 ms wall [M].

## Checks

The paired mode matched all 64 single-token and 8 eight-token
chunks [M] using two independent engines on the same library.
The final single-engine run at width 4 [S] reported 14 timed
steps [M]. Invalid widths, short inputs and mismatched head settings
failed before timing. The final edits changed the output wording
and named the dispatch order.
