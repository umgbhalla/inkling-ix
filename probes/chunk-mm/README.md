# One sum order for decode and prompt chunks

Question: can prompt chunks use Apple's 8x8 matrix instruction and still give exactly the bits of one-token decode?

Yes, on every output checked here, if both add in this order:

~~~
part[p] = chain of fused multiply-adds over the 16-column blocks p, p + P, p + 2P, ..., columns ascending, starting at 0
output  = ((0 + part[0]) + part[1]) + ... + part[P - 1]
~~~

Dense P = 16, experts P = 8.

What was measured on the M4 Max [M] (raw output: probes/results/clean/chunk-order, chunk-chains; the clock varies between runs):

| Fact | Result |
|---|---|
| simdgroup_multiply_accumulate is a left-to-right fused chain | 1,696 of 1,696 sampled outputs bit-equal on products that round; multiply-then-add matches 196 |
| It accepts bf16 weights with f32 inputs and sums | same bits |
| Dense, one token | 512 to 525 GB/s, same as the old gemv |
| Dense, 128 tokens | up to 9.6 TFLOPS (gemmL_32x16); the old 4x4 tile: 4.2 |
| Experts, 512 uses | 5.9 to 7.1 TFLOPS (expert_mL_16x16); the old tile: 3.7 to 3.9 |
| Experts, one token | 2304 columns: about 10% slower. 1152: about equal, with noisy runs |

Dropped: 2-column blocks (cache-hostile in chunks), contiguous chains (fastest in chunks, about 65% slower experts in decode),
one single chain (about 20% slower dense decode), 8-column dense blocks (slower in chunks).

Apple documents neither the instruction's order nor which lane holds which matrix element. Both are measured facts here,
not guarantees. order.swift checks them; run it after every macOS or Xcode update.

~~~sh
swiftc -O -j 2 order.swift -o /tmp/order && ../harness/ixprobe chunk-order --lease gpu -- /tmp/order ../../engine/build/ix.metallib
swiftc -O -j 2 chains.swift -o /tmp/chains && ../harness/ixprobe chunk-chains --lease gpu -- /tmp/chains ../../engine/build/ix.metallib
~~~
