~~~text
id:         E-QUANT-NV
track:      T-MODEL
module:     engine/kernels/moe.metal
status:     built
owner:      ix-astra
depends:    none
produces:   SIMD peak reduction and scaled nearest-even rounding in quant_nvfp4
ladder:     L4 [S] numerical prototype. Report reference gaps. No exact-engine claim.
acceptance: Match both activation widths, the saved greedy IDs and full trace. Time paired decode.
branch:     pk/E-QUANT-NV
~~~

## Method

Q2 and Q5 [S] reuse a peak per SIMD group. The shorter last groups have
8 and 16 [S] active lanes and need only 3 and 5 [S] peaks, respectively.
Both scale candidates use comparisons with scaled E2M1 midpoints [S].
Each midpoint times an E4M3 scale [S] fits exactly in a float. The original
error sum, scale selection and final rescaling remain in the same order.

Build engine/tests/e2m1.swift with swiftc and run it through the shared
ixprobe GPU lease from this checkout. The test checks every finite
nonnegative scale, both signs and 2 [S] floats on either side of each tie.

## Checks

- All 8,890 [M] midpoint cases agreed with nearest-even and the old GPU kernel.
- Old and new full-row kernels agreed on 746,496 [M] words including peaks
  in every block position, zero rows, signed zeros and mixed exponents.
- Against f49656c [S], decode went from 39.0 and 38.9 [M] tokens/s to
  41.7 and 41.7 [M]. The full 26-token [M] trace and the original 128 [M]
  greedy IDs matched byte for byte.
- On combined main at d19f256 [S], the trace also matched byte for byte.
  Both builds agreed with the CPU next-token choice at 26 of 26 [M]
  prompt positions. CPU activations can still differ.

## Paired decode on d19f256 [S]

Each run used the official checkpoint and the same generated head table.
The ixprobe GPU lease was shared across worktrees. Clean runs in both
orders matched all 128 [M] saved IDs for that revision. The clock covers
127 [M] decode steps. Runs concurrent with builds are excluded.

| Run order | Original tokens/s [M] | New tokens/s [M] | Original ms/token [M] | New ms/token [M] |
|---|---:|---:|---:|---:|
| New first | 56.6 | 62.4 | 17.66 | 16.01 |
| Original first | 56.8 | 62.6 | 17.61 | 15.98 |
