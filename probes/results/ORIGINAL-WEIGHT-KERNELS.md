# Kernel tricks that keep the original weights

Web and code research, 2026-12-22: 8 readers, then one check of the 12 most important sources and a ranking. No runs of our own [S], arithmetic is [E].
Written before two results of ours, which come first here.

- **Exact 16-bit operands with the factor outside:** changes the output. ix-astra replayed 73,728 real rows, 23 rounded results differ [M]. Parked, because the same bits come first.
- **Unpacking weights once into threadgroup memory**, as MLX does: 53 to 87% slower in ix-astra's version with two barriers per inner step [M].
- **32 rows per threadgroup with shared inputs:** 6 to 19% faster than the split chains, one balanced order each [M, ix-astra]. The symbolic checker finds the same formulas as the one-token kernel in 8 of 8 cases [M].

- **12-bit packing, the ranking's first idea for writing:** its guess that we packed in the wrong order is wrong. [row-window](../weights/row-window/README.md) uses the same idea, one lane per group of a chain.
  But look at the speed of its raw control [E from its measured times]:

  | Test | Raw kernel reads at | Packed against raw |
  |---|---:|---:|
  | Full head, 926 MB | 492 to 511 GB/s | **-22 to -23%** |
  | Dense pool, reverse order | 312 GB/s | -6% |
  | Dense pool, forward order | 205 GB/s | +2% |
  | Dense stage inside the engine | about 470 to 500 GB/s | not tested |

  Fewer bytes help only where memory is the limit. The dense pool ran far below that, so the test could not show the gain. In the engine the dense stage does run near the limit.
  Next: test it inside a whole one-token step. Up to 1.1 ms of 14.5 [E].
- **The missing prompt time has two parts.** The first prompt after starting the program costs 178 ms extra, once: 636 against 451 ms for 256 tokens [M, ix-astra, median of 6 pairs]. The cause is open: loading weights or preparing kernels.
  The rest is growth: eight 256-token steps in a row take 442, 466, 490, 509, 523, 527, 530 and 533 ms on the GPU [M, ix-astra, preliminary]. The CPU adds 27 ms in total.
  The growth levels off after about 1,024 tokens, where the local attention window is full. So attention is the suspect: up to 91 ms per step.
- **Realistic arithmetic ceiling:** the same mix of fp32 inputs and BF16 weights reaches 10.4 TFLOPS in a longer loop, 8.7 in a short one [M, ix-astra]. MLX is reported at about 10.5 [S].

## Self-drafting with one loop

[inkling-selfspec](https://github.com/TarunTomar122/inkling-selfspec) reports 1.9 times the speed of plain decoding. Not for us now:

- It needs a trained adapter of 30.9M weights, made for Instruct.
- Its gain needs cheap checks. On its H200 setup, checking 16 tokens takes as long as one (179 to 184 ms) and a one-loop draft step 42% of that. Here 8 tokens cost about 2.7 single steps [M], and a one-loop draft token about 0.58 [E].
- It keeps 3.1 to 3.2 tokens per check. With 4 drafts we would pay about 4.3 steps for that [E], so it would be slower than no guessing.
- Useful to know: loops 2 and 3 cannot read the cache of loop 1. Accuracy fell from 46 to 11 of 50.

## Check and ranking

I read code, diffs and logs only and ran nothing. "Inference" marks my own arithmetic.

### Bottom line

- **Writing:** a believable target is 12.0–12.7 ms (79–83 tok/s), not 9.6 ms. No source shows a one-token step near the byte floor with the original weights.
- **Prompts:** about 1,000–1,100 tok/s looks reachable with the same bits. The arithmetic ceiling is about 1,520 tok/s.
- **Do first:**
  1. Test the 12-bit BF16 code again, packed in chain order.
  2. Find the 135 ms per prompt step that your stage table does not explain.
  3. Test whether matrix units reproduce your chains bit for bit.

### Checks on your own numbers (inference)

**Writing**
- The stages add up to 15.5 ms, but the token takes 14.5 ms. They overlap or carry probe cost, so shrink any per-stage gain by about 7%.
- 1/69 s is 14.5 ms, the same as your GPU time. There is no CPU gap left to hide.

| Per token | Bytes | Time now | Rate |
|---|---|---|---|
| Dense BF16 (26.9M weights x 2 B x 48) | 2.58 GB | 5.5 ms | 469 GB/s |
| Experts (352 NVFP4 + 32 MXFP8 reads) | 1.84 GB | 4.4 ms | 418 GB/s |

**Prompts, per 256 tokens**
- 430 tok/s is 595 ms, but the stages sum to 460 ms. **135 ms is unexplained.**
- 570 tok/s is 449 ms, and 1,040 tok/s is 246 ms.
- If the new kernel's whole gain sits in the experts, they now take about 184 ms, or 8.5 TFLOP/s.
- Expert arithmetic alone needs 110 ms at the 14.2 TFLOP/s measured peak. Dense needs 47 ms.
- Reading all experts once is 29.4 GB, about 61 ms at 486 GB/s. Slots of 4 pairs force at least 4 reads (242 ms), slots of 8 at least 121 ms, and slots of 16 at least 61 ms.

### What the sources really show

| # | Source | Verdict |
|---|---|---|
| 1 | megakernel-zoo, 12-bit BF16 | **Real for one kernel.** 4.44 to 3.24 ms at 1 row, 7.16 to 6.87 at 16 rows; original weights, same bits. M5 Max, not M4. The whole-step -3.9% is a bundle with guessing on. [code, lines 1303–1339](https://github.com/dangxingyu/megakernel-zoo/blob/main/engines/inkling-2-mini_m5max/offline-c/engine/mk_kernels.py), [journal](https://github.com/dangxingyu/megakernel-zoo/blob/main/runs-mac/fable-c-m5max-2/notes/journal.md) |
| 2 | megakernel-zoo, exact prompts | **Slower than ours.** 2.61 ms/token in 256-row passes. "No matrix units" is stated there as a consequence of keeping the step's order. [README](https://github.com/dangxingyu/megakernel-zoo/blob/main/runs-mac/prefill-20261123/README.md) |
| 3 | inkling-metal4, NVFP4 repack | **Mostly not for us.** It repairs the 36-byte GGUF block. megakernel-zoo reads the shipped weights as separate code and scale arrays with gate and up rows adjacent. 530 GB/s is M5 Max, kernel only. [code, lines 1083–1290](https://github.com/taharafiq/inkling-metal4/blob/main/engine/v12_kernels.metal) |
| 4 | metal-megakernel (new find) | A second lossless 12-bit layout: 384-byte blocks, 3 whole cache lines, about 2.75 operations per weight. It adds outliers last, so the sum order changes. M2 Max; no isolated Inkling gain found. [packer](https://github.com/saurabhghatnekar/metal-megakernel/blob/main/src/w12_pack.rs) |
| 5 | Strata tuning, depth mix | **Real whole-step gains, bit-exact:** +4.59% and +2.72%. M3 Max, no guessing, BF16 dense but requantized experts. Its baseline ran on one threadgroup. [0009](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning/blob/main/patches/strata-0.2.29/0009-metal-split-single-row-AttnRes-mix-into-per-pair-thr.patch), [0014](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning/blob/main/patches/strata-0.2.29/0014-metal-score-saved-depth-mix-states-one-barrier-group.patch) |
| 6 | Strata, early commit | Real there (+2.53%), because the GPU sat idle 0.92 ms. **Worth nothing to us:** wall time equals GPU time. [results](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning/blob/main/docs/results.md) |
| 7 | oMLX 5538 and 5557 | Merged, same bits. 5538: whole forward -12% on M3 Ultra, -7% on M5 Max. 5557: prompts +12% and +26%, on requantized packs. The baseline had thousands of small kernels. [5538](https://github.com/jundot/omlx/pull/5538), [5557](https://github.com/jundot/omlx/pull/5557) |
| 8 | oMLX 5815 | Same bits by logit hash. GPU step 23.42 to 22.38 ms, of which controllers about 0.6 ms. M5 Pro, requantized pack, 32K context. Open. [PR](https://github.com/jundot/omlx/pull/5815) |
| 9 | Locals 26 | Router 1.16 to 0.50–0.64 ms on M4 Max, synthetic. **The whole-step claim does not add up:** it credits 1.27 ms to a stage that cost 1.16 ms. Sum order changes. Open. [PR](https://github.com/Generated-Computers/Locals/pull/26) |
| 10 | Locals 21 | **Merged, M4 Max, NVFP4/MXFP8.** Batched loop message mix 1.93 to 0.40 ms, difference 0.0. Whole step 22.51 to 21.92 ms, together with a second change. [PR](https://github.com/Generated-Computers/Locals/pull/21) |
| 11 | longctx repo, the 1,040 figure | **Real:** 1,036–1,040 tok/s, M4 Max, official weights, 4,078 tokens. It uses 4,096–8,192-token chunks, not 256. The final stack did not get the full quality gate. [benchmarks](https://github.com/tomascupr/inkling-mini-mac-longctx/blob/main/docs/BENCHMARKS.md) |
| 12 | mlx-serve wide expert tiles | Whole-step +9.3% at 4k, bundled with other changes. M3 Ultra, 8-bit pack. Off below 1,536 rows. Its author reports changed sum order. [code](https://github.com/ddalcu/mlx-serve/blob/main/src/plugins/inkling2/kernels/moe_wide.metal), [PR](https://github.com/ddalcu/mlx-serve/pull/1338) |

**Key find for prompts:** the longctx author reports that MLX's matrix-unit GEMM computes each element as one sequential FMA chain, "checked", on M4 Max. See [EXPERIMENTS, 16:20 entry](https://github.com/tomascupr/inkling-mini-mac-longctx/blob/main/docs/EXPERIMENTS.md) and [patch 0010](https://github.com/tomascupr/inkling-mini-mac-longctx/blob/main/patches/0010-prefill-fused.patch). If that holds, matrix units can follow your 8 chains.

### Writing: 14.5 ms towards 9.6

**1. 12-bit BF16, packed in chain order. Gain 0.6–1.3 ms.**
- **Build:** 6 bytes per 4 weights, one exponent base per row, and rows with outliers left raw. Store weights in the order one chain consumes them, so each group of 4 belongs to one lane.
- **Arithmetic:** 19% of rows stay raw, so bytes fall to 0.81 x 0.75 + 0.19 = 0.80. That saves 0.52 GB, or 1.1 ms at 469 GB/s. It also lowers the floor to about 8.5 ms.
- **Why ours may have failed (guess):** if a chain takes every 8th column, a group of 4 packed weights spans 4 lanes.
- **Bits:** same, with raw rows. Adding outliers last would change them.
- **Kill test:** time the packed read with no decode, then add the decode. Drop it if the full kernel stays above 0.88 of raw. Your 0.90 kernel may already be worth keeping alone.

**2. Depth mix: batch it, split it, score early. Gain 0.3–0.7 ms of the 1.4.**
- **Build:** run each loop pass's 12 message mixes as one launch. Use one threadgroup per (state, query) pair. Score saved states one barrier earlier.
- **Arithmetic:** Locals saved 1.5 ms from a 1.93 ms baseline. Our whole stage is 1.4 ms, so I take a quarter to a half.
- **Bits:** same, if each sum keeps its chains.
- **Kill test:** count mix launches and threadgroups per launch. If the 24 loop mixes are already 2 launches, expect the low end.
- **URLs:** Locals 21, Strata 0009 and 0014 above.

**3. Fold small epilogues into the large kernels. Gain 0.3–0.6 ms.**
- **Build:**
  - output projection + short conv + residual
  - K/V conv + norm + cache write
  - expert down + 8-expert sum + post conv
  - top-8 pick inside gate/up
- **Arithmetic:** Strata removed 184 barrier groups with these for about +3.6%, or 0.7 ms at roughly 20 ms per token. That is about 4 µs each. If we still have 100–150, expect 0.3–0.6 ms.
- **Bits:** same; Strata reports all four bit-exact. The expert-sum fusion is noisy (+1.09 ± 0.98%).
- **Kill test:** count our barrier levels per token. Below about 400, skip most of this.
- **URL:** [results, patches 5, 7, 15, 26](https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning/blob/main/docs/results.md)

**4. Router over 32 threadgroups with a barrier-free pick. Gain 0.2–0.35 ms of the 0.8.**
- **Build:** one simdgroup per expert for the dots, then top-8 inside one simdgroup. Keep our own dot order.
- **Arithmetic:** the published ratio of 0.43–0.55 would give 0.36–0.46 ms. I discount it for the inconsistent whole-step number. It overlaps with the pick in item 3.
- **Bits:** the pick is exact. Their dot is not ours, so do not copy it.
- **Kill test:** swap in only the pick and compare indices on real tokens, ties included.
- **URL:** Locals 26 above.

**5. Expert read rate. Gain 0–0.4 ms.**
- **Build:** align code rows to 128 bytes, fill idle lanes in the last iteration, and try a packed lookup table.
- **Arithmetic:** 1.84 GB at 460 instead of 418 GB/s is 4.0 ms.
- **Counter-evidence:** Locals reaches only 412–418 GB/s on M4 Max, at 4–8 rows. We may already be at the limit.
- **Bits:** same only if tail lanes still feed the right chain.
- **Kill test:** run the kernel with the arithmetic removed. If the plain read also gives about 420 GB/s, stop.
- **URLs:** [Locals 28](https://github.com/Generated-Computers/Locals/pull/28), [packed lookup on M4 Pro, bit-checked, 757 to 708 µs](https://github.com/yug-space/inkling-metal)

**6. Controllers on more, smaller threadgroups. Gain 0.1–0.3 ms of the 0.8.**
- **Build:** 2 ranks per threadgroup for the down step.
- **Arithmetic:** oMLX gained 0.6 ms from a slower baseline. Ours is already below megakernel-zoo's 1.8 ms.
- **Bits:** same; the oMLX test asserts it.
- **Kill test:** change only the ranks per group: 8, 4, 2.
- **Warning:** megakernel-zoo lost 1.2 ms by folding the forget/gain projections into one 576-thread group.
- **URL:** oMLX 5815 above.

**Combined (inference):** item 1 gives about 1.1 ms. Items 2, 3, 4 and 6 share one pool of small stages, so count about 1 ms for all four, not their sum.

### Prompts: 570 towards 1,040

**1. Chunks of 2,048 tokens, after explaining the 135 ms. Gain up to about 110–125 ms per 256 tokens.**
- **Build:** the same kernels on 2,048 rows, with the sliding-window cache enlarged to window + chunk.
- **Arithmetic:** if the 135 ms is a fixed cost per step, it falls to about 17 ms. If it scales with tokens, chunking does not fix it.
- **Support:** longctx spends only 6% of wall time outside GPU evaluation at 4k. MLX's expert kernel falls from 5.6 to 3.3 µs per routed row between 2,048 and 16,384 rows (chip not stated).
- **Bits:** same if no sum depends on row count. MLX's bits change with chunk size because it switches kernels by shape.
- **Kill test:** log GPU start and end times for 16 full 256-token steps. If the GPU is busy throughout, the gap is inside the kernels.
- **URLs:** [MLX 4572](https://github.com/ml-explore/mlx/pull/4572), BENCHMARKS above

**2. Expert kernel on matrix units, one chain at a time. Gain 35–50 ms.**
- **Build:**
  - Reorder columns so each chain's 288 columns (144 for down) are contiguous.
  - Accumulate one chain with 8x8 matrix FMAs, add it to the running total, then start the next. Only two accumulators stay live.
  - Use 16-row tiles at 256 tokens and 32–64 rows at 2,048.
  - Apply scale and activation in registers at the end.
- **Arithmetic:** 1.565 TFLOP at 10.5–11.8 TFLOP/s is 149–133 ms, against about 184 now.
- **Bits:** same only if three things hold: the matrix FMA is sequential, the fold matches, and our one-token kernel multiplies the scale into each weight. NVFP4 value times block scale is exact in half precision, per MLX 4709.
- **Kill test:** one expert, 16 real rows, compare hashes with the one-token kernel. One mismatch ends it.
- **Tile limit:** 32x64 tiles ran at 0.6–0.8x with 24 or fewer rows per expert.
- **Skip this** if your new kernel already works this way.
- **URLs:** [MLX 3918](https://github.com/ml-explore/mlx/pull/3918), [MLX 4709](https://github.com/ml-explore/mlx/pull/4709), moe_wide above

**3. Projections with the same method. Gain 20–25 ms of the 73.**
- **Build:** 64x64x16 tiles in chain order, with K and V in one launch.
- **Arithmetic:** 0.66 TFLOP at 13.5 TFLOP/s is 49 ms. Longctx measured 13.6 on q, gate and o, and 11.7–11.8 on k and v.
- **Bits:** same condition as item 2.
- **Kill test:** the item 2 hash test, on the output projection.
- **URL:** [leaderboard](https://github.com/tomascupr/inkling-mini-mac-longctx/blob/main/results/LEADERBOARD.tsv)

**4. Controllers, norms and glue for many rows. Gain 15–22 ms of the 42.**
- **Build:** share each controller weight read across rows, use one kernel for norm + concat + cast, and fuse expert un-sort with the weighted sum.
- **Arithmetic:** controller arithmetic is only about 2 ms per step at peak, but the stage takes 19. Longctx went from 904 to 987 tok/s with its residual and gate kernels, which is 24 ms per 256 tokens.
- **Bits:** same if each row keeps its chains. Longctx's first version was wrong on short chunks and needed a shape gate.
- **Kill test:** run the controller at 1, 8, 64 and 256 rows. If time grows linearly from 8 rows up, weights are being re-read.
- **URL:** patch 0010 above.

**Combined (inference):** experts 135–149 + projections 50 + attention 15 + glue 22 + gaps 10–25 = 232–261 ms, or about 980–1,100 tok/s. Items 1 and 2 overlap on the experts, so I counted that gain once.

### Where sources conflict

- **Cost of one dependent step:** 0.7 µs isolated and 1.5 in a real graph (koosh, M5); 1.2 (megakernel-zoo, M5 Max); about 2 (TrevorS, M4 Max); 5–7 (mlx-serve). Measure ours.
- **NVFP4 decode:** arithmetic instead of a table is 60–90% slower in megakernel-zoo's step kernels, and Strata lost 6.2% in decode. For wide prompt multiplies it wins (Strata +0.7%, koosh +4%). Use a table for writing and bit arithmetic for prompts.
- **Sharing one expert read across tokens:** megakernel-zoo gains with slots of 4. TrevorS measured 17–25% slower, and [oMLX 5793](https://github.com/jundot/omlx/pull/5793) about 10% slower on M4 Max. Register use decides it.
- **Matrix units and exactness:** metal-megakernel reports they broke exact checking in 2 of 16 runs ([issue 4](https://github.com/saurabhghatnekar/metal-megakernel/issues/4)). It blames the different sum order, which fits item 2 and does not refute it.
- **One persistent kernel for the whole token:** koosh saw silent stale reads. metal-megakernel made it work but slower on Inkling (25.21 against 21.78 ms). Skip it.
- **MLX-Serve's chunk size:** the longctx log says 2,048, its benchmark page says 4,096.

### Not checked

- Any 12-bit result on M4 Max: not found.
- Any speed for exact fixed-order prompts on matrix units: not found.
- Which chip and model shapes produced the MLX 4572 table.
- Whether your new expert kernel already uses matrix units, and what your three packing ratios refer to.
- The rest of the inkling-metal4 host code, mlx-serve's attention kernels, and all chart images.
