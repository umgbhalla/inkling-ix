~~~text
id:         E-ATTN-GRID
track:      T-MODEL
module:     Engine.attentionChunk and engine/kernels/attention.metal query and attention
status:     built
owner:      ix-astra
depends:    P-PROMPT-STEPS
produces:   Dispatch all prompt query and attention heads by token in one grid per stage
ladder:     L4 [S] measured. No change to position functions, reductions, cache reads or rounding.
acceptance: Preserve query scaling, relative bias, ring indexing and summation order. Compare state across partial chunks, cache wrap and the global scaling threshold. Measure prompt costs.
branch:     pk/E-ATTN-GRID
~~~

## One grid for all prompt heads

The old host encoded separate query and attention dispatches for each
token of every visit. Dispatch the 24 heads [S] of all tokens together.
Only scratch pointers move by the token stride. Weight addresses and
the visit's key and value buffers stay fixed. Local attention computes
the same first readable position using the host's window. A zero window
indicates global attention.

The host supplies the same scale for every absolute position that the
individual dispatch would have received, including above 8,192 [S].
Both entry points call the same per-head routines. Cache writes, the
barrier before reading them, the order of accumulation and rounding
are unchanged. Older libraries use the prior per-token dispatches.

For a chunk of 256 tokens [S] across 48 visits [S], the two stages
need 96 dispatches in place of 24,576 [S]. The measured benefit is CPU
encoding time. The one-token path still uses `attention_all`. Since then, global visits past 4,096 positions [S] use `attention_blocks`.

## CPU measurements

Run `probes/chunk-mm/encode.swift` with the same host and head table, the
library from b12f770 [S] and this library. The fallback in the comparison
host also hoists buffer lookups out of the per-token loops. The input
repeats chat to 1,208 tokens [M]. Each column is the median paired CPU
saving for 10 measured pairs [M] per width. The second run reversed
both the width order and the library order. See the clean results in
`ixperf-encode-attn-order*`. The earlier probe printed a different label.

| Width [S] | Original first, ms saved [M] | Changed first, ms saved [M] |
|---:|---:|---:|
| 2 | 0.052 | 0.034 |
| 8 | 0.703 | 0.688 |
| 16 | 1.989 | 1.040 |
| 29 | 3.592 | 1.472 |
| 32 | 3.884 | 1.914 |
| 64 | 6.269 | 7.147 |
| 128 | 12.797 | 11.012 |
| 256 | 36.705 | 19.536 |

A separate replay with 14 pairs [M] at each width saved 27.884 and
30.255 ms of CPU time at width 256 [M]. The `ixperf-encode-ag-*` files
label the first argument old and the second new, so the labels reverse
in the `ba` run. CPU time excludes GPU execution and off-CPU waits.

## Submitted steps and CLI

The whole engine matched at each submitted step. At width 8 [S] both
orders saved 0.364 and 0.931 ms wall per step [M]. At widths 32 and
64 [S] the changed-first runs saved 4.090 and 8.797 ms wall per prompt
chunk [M]. Longer steps had large waits. The original-first run at
width 256 [S] saved 20.855 ms encoding and 10.389 ms GPU but added
263.140 ms wall over 3 pairs [M]. See `ixperf-pcheck-ag-*`.

Separate CLI processes did not establish a throughput improvement.
With background priority on 480 tokens [M] at width 64 [S], the new
path took 1.70 versus 1.61 seconds and 1.93 versus 1.74 seconds [M].
With normal priority on 1,208 tokens [M] at width 256 [S], the new path
took 4.67 versus 4.21 seconds and 4.43 versus 4.84 seconds [M].
The second process was slower in both normal-priority orders.

## State checks

Compile `engine/tests/attention_grid.swift` with the engine Swift sources
except `main.swift`. Run via `ixprobe` with the model and library paths.
The test compares chunks with individual steps across the local window,
ring wrap, global scaling boundary and a position beyond it. All 52
hidden vectors matched bitwise [M], as did keys, values, convolution
history, token and generated IDs. These positions have synthetic gaps.

A continuous prompt of 1,510 tokens [M] also matched through the wrap
and partial tail. Separate executables matched 244,589,572 saved state
bytes [M]. Chat and the short reference with neural drafting and code
with copy drafting matched all 384 reference IDs [M].
