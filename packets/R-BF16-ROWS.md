~~~text
id:         R-BF16-ROWS
track:      T-REF
module:     ref/ixref
status:     built
owner:      ix-astra
depends:    none
produces:   Reuse BF16 widening on selected CPU rows
ladder:     L4 [S] CPU reference. Preserve source bits and subsequent arithmetic.
acceptance: Compare arbitrary row selection and shapes, whole model embedding, draft scores and packed head data. Preserve all bits.
branch:     pk/R-BF16-ROWS
~~~

## Check

The main and draft embeddings matched the saved first visit at all
26 x 2304 positions [M]. All 112 selector scores [M] matched on saved
hidden states and seeded candidates. The 200058-row [S] output table
matched byte for byte across codes, scales, row errors and metadata,
317692554 bytes [M]. Greedy and sampled token ids (temperature 0.7,
seed 12345 [S]) matched for all 26 hidden states [M]. Other CPU work
overlapped the table and token checks, so their timings are excluded.

Median conversion time in microseconds [M] on real selected weights,
alternating the old and new paths in a clean ixprobe run. The small cases
used 12 rounds [M], the table and reference cases used 6 [M].

| Selection | Before | After |
|---|---:|---:|
| Embedding, 26 rows [S] | 136.48 | 73.26 |
| Predecessor | 2.47 | 1.86 |
| Successors, 16 rows [S] | 17.77 | 11.01 |
| Table, 4096 rows [S] | 20656.50 | 10378.81 |
| Reference head, 8192 rows [S] | 47984.10 | 25444.92 |

These times cover conversion alone. Row selection and matrix products
are outside the timed region.
