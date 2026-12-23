# Can an adapter be baked into the stored weights?

Labels: [M] measured by me now, [S] source, [E] estimate with its arithmetic. Weights: the local Instruct file. "x [a..b]" is the median and the full range.

## Short answer

**Keep the adapter separate.**

- **The question changes a little.** The six harness adapters touch only attention q, k, v and o. All 96 of those matrices are plain BF16 in our file, not 4-bit [M]. Only the experts are NVFP4 and MXFP8.
- **Baking into BF16 works, but it weakens and blurs the change.** At strength 1 the opencode adapter keeps 80% of its size, with an error of 62% of its size. The mean of all six keeps only 43% [M].
- **Baking into the 4-bit experts does nothing at all.** With a real adapter that also trains the experts, not one of the sampled 4-bit values moved, at strength 1 or 0.5 [M]. In the MXFP8 layers 1 to 5% of the change survived at strength 1 [M].
- **Baking into FP16 is nearly clean for attention**: 100% kept, 11% error [M]. It costs the 12-bit packing.
- **I could not show an effect on answers.** In one 166-token test the damage from baking was no larger than ordinary rounding noise. That test is too weak to prove either side.

## Why it happens

The changes are tiny: 0.15 to 0.21% of the size of the weights (medians of the six) [M]. A BF16 step is 0.4 to 0.8% of a value, so many changes are less than half a step and round back to the old number. The large weights lose the most. An NVFP4 step is far bigger still.

## How it was measured

- D = strength x 2 x B x A, the change the adapter wants. For the expert adapter the factor is 1 (alpha 32, rank 32).
- D' = decode(encode(W + D)) - W, the change that is really stored.
- **Kept** = the part of D' that points along D. 1 is full strength.
- **Error** = |D' - D| / |D|. 0 is perfect. 1 is as bad as leaving the adapter out.
- Kept separate, both are perfect by definition: 1 and 0.

Encoder checks [M]:

- BF16: all 96 attention matrices come back with 0 changed values.
- NVFP4 and MXFP8: 8 experts in each of 7 layers (0, 6, 10, 17, 19, 20, 23), 446 million values. 0 values and 0 block scales differ after decode and encode.
- Positive control, layer 0 q in NVFP4: with the change made 50 times larger, 79% is kept, at 100 times 98%. So the zeros below are real, not a dead encoder.

## 1. Attention in BF16, the real case

All 24 layers, all four projections [M]. Medians over 96 matrices.

| Adapter | Change vs weights | Kept, strength 1 | Error, strength 1 | Kept, strength 0.5 | Error, strength 0.5 |
|---|---|---|---|---|---|
| pi | 0.15% | 0.71 | 0.69 | 0.43 | 0.84 |
| opencode | 0.19% | 0.80 | 0.62 | 0.52 | 0.79 |
| hermes | 0.18% | 0.79 | 0.64 | 0.50 | 0.81 |
| codex | 0.21% | 0.84 | 0.59 | 0.56 | 0.78 |
| omp | 0.18% | 0.78 | 0.64 | 0.51 | 0.80 |
| dsh | 0.15% | 0.71 | 0.69 | 0.44 | 0.83 |
| mean of six | 0.07% | 0.43 | 0.84 | 0.23 | 0.92 |

- **Strength is not linear after baking.** Baking opencode at 0.5 gives about 0.5 x 0.52 = 0.26 of the full change, not 0.5 [E].
- **Mixing suffers most.** The mean of six is small because the six changes partly cancel, so rounding eats more of it.
- The four projections behave alike: medians 0.77 to 0.79 kept over all adapters at strength 1.
- The looped layers are not special in the weights: opencode keeps 0.81 there, 0.79 before and 0.83 after. Their error is used three times per token. I did not measure whether it builds up.
- Adding the change and later subtracting it does not restore the file: 0.2 to 0.4% of the values stay different. To switch adapters, reload the original.

### On real inputs

The same comparison on the outputs of each projection, with inputs taken from the CPU reference (166 tokens, all 48 layer runs) [M].

| Setup | BF16 kept | BF16 error | FP16 kept | FP16 error |
|---|---|---|---|---|
| opencode, 1 | 0.85 [0.76..0.96] | 0.47 [0.08..0.68] | 1.00 | 0.08 [0.01..0.13] |
| opencode, 0.5 | 0.59 [0.47..0.87] | 0.64 [0.20..0.84] | 1.00 | 0.16 |
| mean of six, 1 | 0.52 [0.39..0.87] | 0.66 [0.19..0.86] | 1.00 | 0.18 |
| mean of six, 0.5 | 0.29 [0.21..0.73] | 0.81 [0.35..0.93] | 0.95 | 0.32 |

So real inputs are somewhat kinder than the weight numbers, but not by much.

## 2. Experts, where the format is really 4-bit

The harness adapters have no expert part. I used the real expert changes of nakranivaibhav/Inkling-2-Mini-opencode-rl [S https://huggingface.co/nakranivaibhav/Inkling-2-Mini-opencode-rl], 8 experts in 7 layers. I fetched only those parts, about 31 MB [E: 7 layers x 4.4 MB].

| Format | Matrix | Change vs weights | Kept, 1 | Kept, 0.5 | Values that moved, 1 |
|---|---|---|---|---|---|
| NVFP4, layers 0 to 19 | w13 | 0.13% | 0 | 0 | 0 |
| NVFP4 | w2 | 0.02% | 0 | 0 | 0 |
| MXFP8, layers 20 to 23 | w13 | 0.13% | 0.049 | 0.024 | 1.9% |
| MXFP8 | w2 | 0.02% | 0.009 | 0.004 | 0.35% |

[M]. New block scales or the old ones: same result. A tool that merges this adapter into the 4-bit experts and re-encodes them this way drops the NVFP4 expert part without any warning.

## 3. What if attention were 4-bit or 8-bit too?

Not our case. It matters for other people's quantized files. Layers 0, 5, 6, 11, 17, 23, all four projections, opencode at strength 1 [M].

| Start | Format | Kept | Error |
|---|---|---|---|
| Weights already quantized, then add | NVFP4 | 0 | 1.0 |
| Weights already quantized, then add | MXFP8 | 0.08 | 0.97 |
| Add to BF16, then quantize | NVFP4 | 1.00 | 13.6 |
| Add to BF16, then quantize | MXFP8 | 1.27 | 8.6 |

Adding first lets the change through on average, but under noise about 9 to 14 times its own size. Values above 1 are probably BF16 numbers that sit exactly halfway between two coarser steps, where a tiny change tips the rounding. The mean of six and strength 0.5 are in the CSV: 0 kept in NVFP4 there too, when the start is already quantized.

## 4. Does the model answer differently?

One short coding chat, 166 tokens, whole model on the CPU reference [M]. "Exact" is W + D in 32-bit. Distance is the mean KL between next-token predictions.

| Compared with exact opencode, strength 1 | Distance | Top token differs |
|---|---|---|
| no adapter | 0.055 | 12 of 166 |
| separate (same math, other rounding order) | 0.055 | 17 |
| baked BF16 | 0.061 | 11 |
| baked FP16 | 0.069 | 14 |

**This test cannot separate them.** Two ways to compute the same thing already differ as much as having no adapter at all. Tiny rounding differences grow through 48 layer runs. So one short text cannot show what baking costs. It also cannot show that baking is safe: a small steady push can matter over a long agent run while a single text hides it. Strength 0.5 and the mean of six gave 0.062 and 0.063 baked in BF16, with no separate-order control for those two.

## Choice for the engine

| Way | Loss in the change | Extra reading per token | Switching |
|---|---|---|---|
| **Separate** | none in the weights | 53.5 MB in BF16, about 0.8% | swap a 27 MB buffer |
| Baked FP16 | 11% error | 362 MB, about 5% | 0.9 GB per adapter |
| Baked BF16 | 20% weaker, 62% error (opencode) | none | 0.7 GB per adapter |

- Separate [E]: 13.37 million values x 2 (24 layers become 48 runs) x 2 bytes = 53.5 MB. At 510 GB/s that is 0.10 ms of a 13.9 ms token. The extra steps and waits on the GPU are not counted. The 510 GB/s comes from a sibling report (exp-engine-fit.md), I did not measure it.
- FP16 [E]: the four projections take 906 MB in 16 bits and 725 MB in the engine's 12-bit packing. (906 - 725) x 2 runs = 362 MB more per token, 0.71 ms. It also needs kernels that read FP16.
- Baked BF16 keeps the 12-bit packing: 725.1 MB before, 725.3 MB after for opencode [M]. My packing count matched the engine's own packer on 40 of 40 matrices [M]. The packed table now on disk was made from the Base file, not Instruct.
- If you combine adapters, sum the changes first and round once at most. Better, keep the sum separate.

## Limits

- **Closeness in weights is not quality in use.** 80% kept does not mean 80% of the gain on a coding benchmark. No agent task was run. That needs paired runs on real tasks.
- The rounding here is plain nearest. Smarter rounding (random or error-spreading) was not tried. It could remove the bias but would add noise.
- The expert result covers 8 of 128 experts in 7 of 24 layers, and one adapter.
- Real inputs come from one 166-token English coding chat, and are the inputs without the adapter.
- The reference uses 32-bit sums on the CPU. Its noise need not equal the engine's noise on the GPU.
- The first four-setup model run mapped the 20 GB weight file several times and showed 34.8 GB resident at its peak, above the 12 GB limit if mapped file pages count. I then shared one mapping. The next run used 1.8 GB of its own memory when sampled, but still showed 28.6 GB resident at its peak, nearly all of it file pages the system can drop. I did not sample the first run's own memory.

## Files

In /path/to/adapters/out:

- exp-quantized.py: formats, checks, weight measurements
- exp-quantized-run.py: whole-model runs on the CPU reference
- exp-quantized-bf16.csv (1,344 rows), exp-quantized-whatif.csv (480), exp-quantized-experts.csv (448), exp-quantized-inputs.csv (2,688), exp-quantized-logits.csv (8)

The FP16 weight numbers, the positive control and the packer check came from small throwaway scripts and have no CSV. FP16 on real inputs is in exp-quantized-inputs.csv.
