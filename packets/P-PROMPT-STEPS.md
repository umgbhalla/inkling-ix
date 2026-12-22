~~~text
id:         P-PROMPT-STEPS
track:      T-HW
module:     probes/chunk-mm/steps.swift
status:     built
owner:      ix-astra
depends:    P-STEP-COST
produces:   Extend paired checks to long verification and prompt chunks with separate CPU encoding time
ladder:     L4 [S] measured. Preserve all state comparisons.
acceptance: Preserve short-step mode. Check a full draft width, include partial prompt tails for equality, and exclude warmup, partial and final-head prompt chunks from timing.
branch:     pk/P-PROMPT-STEPS
~~~

## Usage

Compile `probes/chunk-mm/steps.swift` with the engine sources listed in
its header. Run the binary through `ixprobe` with GPU and memory leases.

~~~text
steps [--prompt] MODEL IDS WIDTH FIRST.metallib [SECOND.metallib]
~~~

The default measures verification with a pick at each position. It takes
widths through `KVLayout.draft` (29 [S]) and skips an incomplete tail.
Prompt mode accepts widths through `KVLayout.chunk` (256 [S]). It runs
the entire prompt, including any tail, and picks only at the last position.

Supply at least 4 [S] complete chunks. Both modes exclude the first 2 [S]
chunks from the samples. Prompt mode also excludes the last chunk, even
when full, because it includes the output head. The paired check still
compares keys, values, history, scratch, picks and token after every chunk.

Encode time ends before command buffer submission. GPU time comes from
the command buffer. Wall time includes encoding and the wait for completion.
The paired changes are medians of differences at matching positions. Calls
run serially. These measurements do not give pipelined generation speed.

## Checks

| Mode | Engines [S] | Input tokens [M] | Width [S] | Chunks run [M] | Timed per engine [M] |
|---|---:|---:|---:|---:|---:|
| Verification | 1 | 64 | 1 | 64 | 62 |
| Verification | 2 | 151 | 29 | 5 | 3 |
| Prompt | 2 | 64 | 16 | 4 | 1 |
| Prompt | 2 | 64 | 13 | 5 | 2 |
| Prompt | 1 | 64 | 13 | 5 | 2 |
| Prompt | 2 | 1208 | 256 | 5 | 2 |

Separate engines on the same library matched all paired states. Recomputing
the medians and paired deltas from the printed samples agreed within print
precision. Missing arguments, invalid widths and short input failed before
timing. The final wording uses the same label for any sample count.
