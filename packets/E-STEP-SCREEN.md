~~~text
id:         E-STEP-SCREEN
track:      T-MODEL
module:     engine/kernels/head_screen.metal and Engine.encode
status:     built
owner:      ix-astra
depends:    E-HEAD-ORDER
produces:   Reuse packed rows across short verification steps
ladder:     L4 [S] measured. Preserve the scalar summation order, interval endpoints and final selection.
acceptance: Compare both bounds for every row and token. Check control flags, fallbacks, complete state and generated ids. Measure individual and full verification steps for short widths.
branch:     pk/E-STEP-SCREEN
~~~

## Computation

An aligned pair of words covers one lane's 5 bytes [S]. Decode each
block once and use it for 2, 3, 4 or 8 consecutive heads [S]. Each
dot retains the single-head lane order and folds partial sums in
increasing lane order. Both kernels call the same outward interval
calculation.

Give each concurrent head its own norm, bounds and control words.
The maximum extra allocation is 11203416 bytes [S] for a chunk of
at least 8 tokens [S]. Reuse the shortlist and full-head buffers in
token order. The indirect gather reads the control words belonging
to that token. A single head or a library without the complete kernel
set uses the scalar screen. A missing table still uses the full head.

## Checks

- The CPU and Metal checks in `verify.swift` matched 34297 result
  words and 17193163 padding words [M]. The new check compares both
  endpoints to the single-head kernel with a noncontiguous token
  stride, unequal norms, one infinite norm and trailing sentinels.
- Each batch kernel matched 38411136 endpoints [M] from 96 real
  hidden states [M] on the full vocabulary. All short widths from
  2 through 8 [S] matched in the paired engine check, in both orders.
- A separate host check compared scratch, cache bytes, history,
  generated ids and final token with the original library. The
  normal and table-missing runs covered 141 positions, 74 picks
  [M], empty and partial head ranges and the maximum draft width.
  The normal run compared 4001160 final-head endpoints [M].
- Set an in-memory row error to NaN, then set all errors high to force
  shortlist overflow. All 18 forced fallbacks and 18 normal picks
  [M] matched. Every slot's fallback flag reset on reuse. The table
  on disk was untouched.
- A library with the batch kernel for width 3 [S] removed, and all
  others present, matched the original in 21 complete chunks [M].
  This checks the scalar dispatch for an incomplete kernel set.

## Verification time

Compare with 0e9ba72 [S] in `probes/chunk-mm/steps.swift`. The first
64 tokens [S] of each input ran with every head active. Skip partial
tails and the first 2 steps [S] on each engine. The paired savings
are medians of same-input GPU differences. All times are in ms [M].

| Input | Width [S] | First library | Old GPU [M] | New GPU [M] | Paired saving [M] |
|---|---:|---|---:|---:|---:|
| Code | 2 | Old | 21.043 | 20.854 | 0.162 |
| Code | 2 | New | 20.225 | 19.873 | 0.308 |
| Prose | 4 | Old | 27.959 | 27.381 | 0.612 |
| Prose | 4 | New | 27.984 | 27.470 | 0.401 |
| Code | 8 | Old | 40.278 | 38.414 | 2.082 |
| Code | 8 | New | 40.271 | 38.069 | 2.134 |

The saved `ixperf-pair-h1b-*` runs [S] use the same Metal binary
before tightening the check for incomplete libraries. The final
`ixperf-pair-h2-*` runs [S] include that check. The final repeat at
width 8 [S] overlapped CPU work and is used only for equality.

## Neural drafter integration

The neural drafter in 7d07ea7 [S] also needs the final normalized
hidden state. When it is active, compute that state once for every
token in the chunk and let both consumers read `y`. Removing `last`
saves 9216 bytes of scratch per padded token [S]. When drafting is
off, compute only the requested heads. For this revision include
`Drafter.swift` when compiling the engine or the step probe.

The draft check matched 1612800 bytes of hidden states and 2172 bytes
of ids and printed confidences [M]. Ran the old and new binaries with
neural drafting enabled and disabled on prompts of 26, 64 and 151
tokens [S]. Each of the 3 continuations had 128 matching token ids [M]
across all four configurations. Copy drafting also matched the saved
26-token prompt continuation [M].

The adaptive policy changes the number of checks with timing. On the
short prompt it issued 9 neural steps before and 6 after [M]. Observed
throughput fell from 63.1 to 55.9 tokens/s [M] on that single trial.
On the code prompt, rates were 64.9 and 63.2 tokens/s [M]. The fixed
width comparisons above isolate screening. These short variable-policy
trials establish parity of the outputs only.
