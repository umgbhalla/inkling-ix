# One sum order for decode and prompt chunks

On this Mac, the matrix instruction can produce the same stored bits as
one-token decode. The order matters both within a chain and between chains.

## Order

Let B be the number of columns in a block and P the number of chains.
Number blocks from zero. For chain p, visit blocks p, p + P, p + 2P, ...
in that order, stopping at the end of the row. Within a block use increasing
column order. Keep the accumulator across all blocks in the chain.

~~~text
for each p in ascending order
    part[p] = +0.0
    for each column c assigned to p, in order
        part[p] = fma(x[c], weight[c], part[p])
output = +0.0
for each p in ascending order
    output = output + part[p]
~~~

All accumulators, fused operations and final additions use f32 [S].
The input weight here is the decoded, scaled weight. Apply any required
BF16 round only after the final fold. Raw output logits skip that round.

| Engine path | B [S] | P [S] |
|---|---:|---:|
| Dense, including the output head | 16 | 16 |
| NVFP4 expert | 8 | 8 |
| MXFP8 expert | 16 | 8 |

The block size in this table describes summation. Quantization scales have
their own block sizes. The order and lane layout of the matrix instruction
are observations on this machine. Check them after changing macOS, Xcode
or hardware.

## Checks

From the repository root, use an engine library built from the checkout.
Run one probe at a time. Choose a fresh result name for each run.

~~~sh
for probe in order chains verify plan; do
  taskpolicy -b nice -n 19 swiftc -O -j 2 "probes/chunk-mm/$probe.swift" -o "/tmp/ix-$probe" || exit 1
  probes/harness/ixprobe "chunk-$probe-$(date +%s)" --lease gpu,mem --repeat 1 -- \
    "/tmp/ix-$probe" engine/build/ix.metallib || exit 1
done
~~~

- `order.swift` checks the lane layout and compares a scalar fused chain
  with the matrix instruction. On inputs with all fraction bits, the
  mixed f32/BF16 path matched 1696 of 1696 samples [M]. Separating the
  product and addition matched 186 [M]. With both inputs f32 the counts
  were 1696 and 196 [M].
- `chains.swift` compares each chunk kernel with its own one-token order.
  Concurrent jobs use separate output storage. The speed control has a
  different sum order and is excluded from the equality check.
- `verify.swift` checks the production library against independent scalar
  sums, including carries, rounding ties, both head paths and partial
  tiles. A close token decision catches an obsolete head reduction.
- `plan.swift` checks both planners for all expert widths and every step
  size from 2 to 512 tokens. The maximum case
  fills 312 wide records [M]. A second case would overlap 8 records [M]
  if the smaller classes still started at slot 128 [S] after the wide class.

## Measurements

These are short runs on the M4 Max [M]. GPU clocks vary. The fixed probe
used full-fraction inputs, disjoint outputs and the production kernels.
Each row gives both measurements in milliseconds [M]. Each library passed
all 17 comparisons [M]. See `probes/results/clean/ixperf-full-old` and
`probes/results/clean/ixperf-full-thin`.

| Workload [S] | Earlier library [M] | Current library [M] |
|---|---:|---:|
| Dense, 128 tokens, 2304 columns | 1.170, 0.830 | 0.476, 0.476 |
| NVFP4, 512 items, 2304 columns | 1.386, 1.387 | 1.577, 1.103 |
| NVFP4, 512 items, 1152 columns | 0.735, 0.735 | 0.445, 0.445 |

The earlier exploration at ce7cc79 [S] reported peak dense throughput of
9.6 TFLOPS [S] for the experimental tile. The archived `chunk-chains`
run gives 5.67 TFLOPS [M] for that tile. The corrected production run
above gave 3.81 TFLOPS [M]. These runs use different inputs and output
layouts. The previous peak was not reproduced here.

The earlier sweep discarded blocks of 2 columns [S] for poor chunk
locality. Contiguous chains slowed expert decode by about 65% [M].
A single chain slowed dense decode by about 20% [M]. Dense blocks of
8 columns [S] were slower on prompt chunks. The earlier data remain in
`probes/results/clean/chunk-order` and `probes/results/clean/chunk-chains`.
