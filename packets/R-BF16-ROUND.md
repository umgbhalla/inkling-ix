~~~text
id:         R-BF16-ROUND
track:      T-REF
module:     ref/ixref/formats.py
status:     built
owner:      ix-astra
depends:    none
produces:   Reduce temporary allocations in CPU nearest-even BF16 rounding
ladder:     L4 [S] numerical reference. Preserve every tested float word. No exact-engine claim.
acceptance: Compare stored words at ties and adjacent values. Preserve float32 outputs and input ownership. Measure representative shapes.
branch:     pk/R-BF16-ROUND
~~~

## Change

The right shift allocates a private array. Keep the parity bit in it,
add the rounding bias and original unsigned words there, then clear
the low half. These additions are modular unsigned integer operations.
The original floating input is untouched, even for read-only arrays.

## Evidence

`python3 ref/tests/round_bf16.py` checks all 65,536 high halves [M],
each with 8 low halves [S] including both sides of a tie, signed
zero and nonfinite patterns. Compare all 524,288 words [M] to the
original expression. Check ties separately against the even high half.
Repeat on read-only reversed input. Shape, type, independent output and
the original input bytes are checked. Normalization and routing on
9 real visits [M] of the t1 trace and corresponding weights matched
all 569,088 float words [M] across 18 calls [M].

On the Mac, run both functions on the same input. Alternate order for
12 rounds [M], retaining the median time per call. Use a single
low-priority CPU thread and the grouped CPU and GPU lease. The table
gives paired medians from both clean runs. Exclude a run overlapping
compilation. The small cases use the recorded final hidden states.
The larger inputs are seeded float arrays with representative shapes.

| Shape [S] | Old us [M] | New us [M] | Old repeat us [M] | New repeat us [M] |
|---|---:|---:|---:|---:|
| 1 x 2304 | 36.408 | 30.622 | 30.183 | 29.536 |
| 26 x 2304 | 522.187 | 464.957 | 483.090 | 378.032 |
| 128 x 2304 | 2357.500 | 1932.221 | 2465.325 | 2081.581 |
| 151 x 24 x 1024 | 30612.000 | 27849.812 | 27458.646 | 21828.125 |

On the largest input, separate clean processes measured peak RSS
growth of 45,088,768 bytes before and 14,860,288 bytes after [M].
The output byte digests matched. This measures the rounding operation
only. It does not establish a full-model speedup.
