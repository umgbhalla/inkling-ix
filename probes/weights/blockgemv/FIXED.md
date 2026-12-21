# Fixed-width BF16 and paired raw GEMV

The full-head result alone cannot tell us whether to compress every dense
projection. The decision uses separate sweeps for each working set. Compare
against the faster of the original and paired raw kernels, using the
[original threshold](../../results/PERF2-IXLEAN-KERNELS.md) of 0.85 [S]
times raw on both. All three paths use the same weights and inputs.

## Storage and arithmetic

Block constants and layout here are [S]. There are 64 words per block.
The descriptor table has a 32-bit entry per block. Each block has a reserved
96-byte payload. For exponent spans up to 15, the descriptor is the maximum
exponent. Store 64 sign/mantissa bytes and 32 bytes of paired exponent deltas.
The earlier weight in a pair takes the lower nibble. For wider spans, store
the whole block in a raw side table, leave the reserved slot empty and set
the descriptor to the side index shifted left by 8. Index 0 is a dummy
block for regular reads. This design includes the cost of unused slots,
the dummy block and the side table. A per-word escape list has different costs.

The kernel selects the complete word before the multiply. This keeps the
original order even for exceptions. The [scalar proof](../../../lean/spec/IxSpec/BlockCode.lean)
applies to regular codes. The L1 [S] check here is bitwise against the raw
probe, with an independent CPU cancellation case. The paired raw kernel
reads the original words with the same thread mapping and unrolling as
the fixed decoder. This separates gains from changing the schedule from
gains due to compression.

## Cold sweep

Use the [build and lease commands](README.md#reproduce-on-the-target-mac)
with `sweep` in place of `full`. Concatenate each run's meta and out files
into a log. Use `python3 summarize.py LOG...` from this directory. It rejects
contaminated or incomplete runs.

Read each layer BF16 matrix of at least 1000000 [S] bytes once per dense
pass. The head pass reads the full padded matrix once. Reuse across passes
is separated by a working set larger than the cache. No forced cache flush.
The input vector is synthetic and fixed. Each pass is one command buffer
with a separate output per matrix. GPU time excludes the CPU encoding,
packing and bit checks. Wall time runs from commit through completion.
After a reference pass and 3 [S] warm-ups, rotate the starting path across
9 [S] timed rounds. All subsequent outputs must match the first raw pass.
Negative indices in the logs mark the reference and warm-ups.

| Pool [M] | Matrices | Output rows | Raw bytes | Fixed bytes | Side blocks |
|---|---:|---:|---:|---:|---:|
| Dense | 144 | 261120 | 1288175616 | 1010296064 | 30394 |
| Head | 1 | 201024 | 926318592 | 726176640 | 19454 |
