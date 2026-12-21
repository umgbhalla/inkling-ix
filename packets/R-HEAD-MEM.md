~~~text
id:         R-HEAD-MEM
track:      T-REF
module:     ref/ixref/head_screen.py
status:     built
owner:      ix-astra
depends:    R-BF16-ROWS
produces:   Reuse temporary storage in the CPU output-table builder
ladder:     L4 [S] measured equality of packed bytes and bounds to the existing CPU builder.
acceptance: Preserve operation order and outward row errors. Compare all packed files on the full model, test uneven and zero blocks, and measure peak resident memory and time.
branch:     pk/R-HEAD-MEM
~~~

## Result

Reuse the magnitudes buffer for code selection and reconstruction. Subtract
into a single float64 [S] buffer, then reuse it for all squared norms. The
sum direction, precision, margin and upward rounding are unchanged.

On 8193 rows in chunks of 4096 [S], fresh single-threaded Python processes
in alternating old/new/new/old order reported the following values [M].
Peak is process maximum resident memory in decimal MB. Each process ran
directly under a separate clean ixprobe with CPU, GPU and memory leases.

| Path | Time in ms [M] | Peak MB [M] |
|---|---:|---:|
| Old | 832.59, 854.63 | 500.35, 500.53 |
| New | 813.04, 823.57 | 268.22, 268.19 |

The full 200058-row table [S] matched all 317692554 bytes [M] of codes,
scales, outward errors and metadata. That run overlapped other CPU work
and contributes only the byte comparison. The small test checks halfway
ties, tiny and zero blocks, signed zero, an uneven tail, serialized codes
and the least float32 [S] upper bound on the original expression.
