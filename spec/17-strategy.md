# 17 · Strategy: weights, compression, drafters

## Weight format
- **EXACT target = the official file only** (NVFP4 + MXFP8 experts, bf16 dense). Every GGUF/MLX/GPTQ requant is a different model: FAST or baseline use only.
- Dequantising to bf16 is not exact either: training used quantised activations, so experts need activation fake-quant (spec/13).

## Bytes per decoded token (B=1, short context)
dense 2.73 + experts 1.84 + unembed 0.93 + local KV 0.16 = 5.66 GB. Two thirds is plain bf16, not experts.

## Lever 1: lossless bf16 block code (L1) [M size, E speed]
5.66 -> 4.72 GB/token (probes/results/WEIGHT-ENTROPY.md).
Ceiling at 500 GB/s: 88 -> 106 tok/s. At 400 GB/s: 71 -> 85.
Decode is about 15x bandwidth-bound, so there is spare compute, but the unpack cost is unmeasured. Kill if an unpack+gemv kernel is not faster end to end than raw.
Proof: decode(encode(w)) = w for all bf16 bit patterns, plus a full-file check.

## Lever 2: speculative decoding (L2)
Verify cost for n tokens in one step, assuming independent uniform expert choice (pessimistic if neighbouring tokens share experts) [E]:

| n | raw GB | x one step | lossless GB | x one step |
|---|---|---|---|---|
| 1 | 5.66 | 1 | 4.72 | 1 |
| 2 | 7.38 | 1.3 | 6.44 | 1.37 |
| 3 | 9 | 1.59 | 8.06 | 1.71 |
| 4 | 10.51 | 1.86 | 9.57 | 2.03 |
| 8 | 15.69 | 2.77 | 14.75 | 3.13 |

A draft pays only if mean tokens per step > that ratio + drafter cost.
Drafter order:
1. Prompt lookup / n-gram: no weights. Default, off when it stops hitting.
2. Existing Instruct heads tried on Base: DSpark (official mtp.safetensors, 0.64 GB), DFlash2 (incoai, 0.99 GB). Both built for Instruct; acceptance on Base unknown (GAP-PS-01).
3. If those are poor: fine-tune a DSpark head on Base features. Needs rented GPU (D4).
Draft length must adapt per step. Drafts must checkpoint conv state (TRAP-61) and tap visits 5/23/41/48 (TRAP-88).

**Dropped: 1-pass self-draft.** One draft token costs about 0.58x a full step (24 of 48 visits + unembed). Three drafts + verify = 3.6x for at most 4 tokens. Also out of distribution: Base was trained at 3 passes only.

## Lever 3: host and kernels
MTL4 queue, precise math + contract(off), pipeline archive, MTLIO loading (METAL-UNDOC.md).

## FAST mode (separate leaderboard, L4)
Quantise dense + unembed first (3.66 GB); experts are already 4-bit. Ceiling ~136 tok/s at Q8, ~182 at Q4 (ROOFLINE-BASELINE.md). Quality-gated.

## Order
1. ix-ref on official weights, checked against another engine.
2. Exact GPU engine, raw bf16.
3. Lossless block code.
4. n-gram, then heads.
5. FAST.
