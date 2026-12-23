# LoRA at run time on quantized models: reader notes (2026-12-23)

Labels: [M] measured here, [S] source, [E] estimate. PR states are as read on 2026-12-23.

Keep the adapter separate, or merge attention into F16. The harness-hub adapters touch only attention, which is BF16 in the checkpoint, so the 4-bit merge problem does not apply to them. But a BF16 merge still loses part of the update: the rounding error is 0.62 to 0.68 of the delta size, against 0.11 to 0.14 for F16 at the same file size [M, weight-space only]. A separate rank-32 adapter costs about 26.7 million multiply-adds per token, about 3% of base q/k/v/o work [E]; reported overheads in other runtimes run from 5-10% per token up to 35-55% per layer, so kernel count matters more than maths. llama.cpp source and the splash PR both apply one adapter layer in all three loop passes. Known traps: PEFT versus checkpoint tensor names, fused k/v paths that skip the adapter, prompt caches not keyed by adapter, and lower drafter acceptance.

## Claims

1. The four attention projections the adapters touch (q/k/v/o) are stored as BF16 in the local Inkling-2-Mini checkpoint (layer 0 headers read; layers 0, 12, 17, 23, 6 loaded). Only the routed experts are packed 4-bit/8-bit. So these adapters never need a merge into NVFP4/MXFP8 weights, as long as our engine keeps attention at BF16 or better. [M]
   - Source: /path/to/models/Inkling-2-Mini-Instruct (safetensors headers); script /path/to/adapters/out/read-runtime-delta.py
   - Why: Removes the main quantized-merge problem for the harness-hub adapters. Check what type the engine itself stores attention in.

2. Merging into BF16 is still lossy, because the deltas are tiny (Frobenius size 0.19% of the weight for opencode, 0.15% for pi, medians). About 61% (opencode) and 68% (pi) of weights do not change at all. Rounding error is 0.62x and 0.68x the size of the delta; the component along the delta falls to 0.81 and 0.72. For inputs inside the adapter's A row space the error is 22% and 30% of the delta output. [M] Medians over 12 matrices (unchanged share: 20 matrices). Weight-space only: no task score measured.
   - Source: /path/to/adapters/out/read-runtime-bf16.py and read-runtime-delta.py
   - Why: A plain BF16 merge gives a weakened, noisier adapter. Any A/B test of a merged file should know this.

3. Merging the same deltas into IEEE F16 (same 2 bytes per weight) keeps the delta projection at 1.00 and cuts the error to 0.11x (opencode) and 0.14x (pi) of the delta; 1.2% and 1.5% for inputs in the A row space. [M] Same 12 matrices, weight-space only.
   - Source: /path/to/adapters/out/read-runtime-f16.py
   - Why: Cheapest route to test: merge attention into F16, zero extra work per token, no larger file. Needs a check that the engine kernels accept F16 attention weights.

4. Naive merge into already-quantized 4-bit weights can delete the adapter. Scale-QLoRA reports Llama-3.1-8B NVFP4 on Banking77 falling from 93.0 to 55.6 (base 49.2) with dequantize, add, round-to-nearest; losses reach 39 points. On two 100B+ MXFP4 mixture models the loss was much smaller, 3.6 points or less. [S]
   - Source: https://arxiv.org/abs/2609.04526 (tables in https://arxiv.org/html/2609.04526v1)
   - Why: Applies to adapters that include experts, such as nakranivaibhav/Inkling-2-Mini-opencode-rl. Do not fold those into the NVFP4 experts by simple rounding.

5. A small local test agrees: opencode and pi attention deltas added to an already 4-bit affine grid (groups of 64) changed 0% of codes when the grid was frozen, and kept about 3% of the delta when the grid was re-derived. At 8 bits: about 0 to 1% frozen, 4 to 8% re-derived. [M] Synthetic grid on attention weights, not real NVFP4 experts; medians of 12 matrices.
   - Source: /path/to/adapters/out/read-runtime-ongrid.py
   - Why: If attention is ever quantized, merge first from BF16/F32 and quantize after, or keep the LoRA separate.

6. Run-time cost by arithmetic: one rank-32 q/k/v/o adapter has 13,369,344 parameters and needs 26,738,688 multiply-adds per token, because the looped layers use it three times [M, counted from tensor shapes]. That is 2.95% of base q/k/v/o attention work (905,969,664) [E]. In F16 it reads 53.5 MB per token, or 3.9 GB/s at 72 tokens/s [E]. It adds 384 small matrix products per token (48 x 4 x 2) [E].
   - Source: Adapter headers in /path/to/adapters/hf/opencode/adapter_model.safetensors; arithmetic in read-runtime.md
   - Why: The maths is cheap. The risk is the number of small GPU kernels, so batch q/k/v into one A and one B product.

7. Measured overheads elsewhere are larger than the arithmetic suggests. SGLang's Inkling-2-Mini LoRA PR reports 6-7% lower decode throughput at 32 concurrent requests on one B200. A community llama.cpp card reports about 5-10% for a rank-16 attention adapter. EpiLoRA measures 35-55% extra per Qwen3-8B layer at 1 to 16 decode tokens for vLLM's tuned or dual-stream kernels on Hopper with an FP8 base and a rank-64 adapter, against 4-9% for its fused version. [S]
   - Source: https://github.com/sgl-project/sglang/pull/53710 ; https://huggingface.co/banyohavlusu23/Inkling-2-Mini-Compact-Coder-8GB-GGUF ; https://arxiv.org/html/2611.03899v1
   - Why: Single-chat decode is the worst case for separate LoRA kernels. None of these are M4 Max numbers. The llama.cpp figure is a card claim without a shown test.

8. llama.cpp applies LoRA at run time as base(x) + scale*B(A(x)), leaving the quantized weight untouched. In the looped model, extra passes copy the same layer weight pointers, so one adapter tensor is applied in all three passes. Inkling-2 q, k, v, o, gate, relative and sink projections all go through that function. [S, source read; not run]
   - Source: https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp ; https://github.com/ggml-org/llama.cpp/blob/master/src/models/inkling2-loop.cpp ; https://github.com/ggml-org/llama.cpp/blob/master/src/models/inkling2.cpp
   - Why: Confirms the loop rule: 24 adapter layers, used 48 times. It is a reference to compare our engine against.

9. Tensor names are the main known load bug. Transformers renames attn.wq_du to self_attn.q_proj.linear, and PEFT saves the new names. vLLM main rejects them with a ValueError; renaming the keys by hand to the checkpoint names works. Fix PRs 70778 and 60656 were still open on 2026-12-23. [S]
   - Source: https://github.com/vllm-project/vllm/issues/70774 ; https://github.com/vllm-project/vllm/pull/70778 ; https://github.com/vllm-project/vllm/pull/60656
   - Why: Our loader should accept both name sets and fail loudly on any unmatched tensor. The six local adapters already use checkpoint names.

10. llama.cpp's converter also failed on Inkling-2 adapters (the .linear. segment and the attention gate). PR 33055 fixed this, merged 2026-11-25, tested on a 240-tensor attention adapter. Per-expert adapters still needed an outside patch at tag b12649, according to one publisher. [S]
   - Source: https://github.com/ggml-org/llama.cpp/pull/33055 ; https://github.com/ggml-org/llama.cpp/issues/33054 ; https://huggingface.co/schneewolflabs/Inkling2-26B-compact-thinking-GGUF
   - Why: Attention-only adapters convert today. Expert adapters need extra care.

11. Apple-side precedent: an open PR to incoai/splash adds run-time LoRA for Inkling-2-Mini on Metal. It loads the harness-hub pi adapter in both name forms (96 projections, scale 2, 26,738,688 bytes). It also describes a trap: the fused key+value projection on sliding layers ignored LoRA and would have silently dropped the k/v update. [S, author's tests on an M5 Pro; no speed figure seen]
   - Source: https://github.com/incoai/splash/pull/1234
   - Why: If our engine fuses q/k/v or k/v in any path, check every fused path for the adapter, prefill and decode separately.

12. SGLang support is an open PR, not main. It serves attention, expert and unembed LoRA over the original NVFP4/MXFP8 checkpoint by adding expert deltas between the quantized kernels. Limits: one adapter per batch, rank a power of two and at least 16. A tester running BF16 weights compared unmerged with merged on 5 prompts: 3 matched over 16 tokens, 2 split at low-margin tokens, max logprob gap 0.23. [S]
   - Source: https://github.com/sgl-project/sglang/pull/53710
   - Why: Greedy text equality is not a safe pass/fail test for merged versus separate. Compare logprobs.

13. vLLM main applies LoRA to Inkling-2 attention, but its NVFP4/MXFP8 experts take no adapter; only BF16 experts do. An open PR adds quantized-expert LoRA on Hopper and says the overhead has not been benchmarked. [S]
   - Source: https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/nvidia/lora.py ; https://github.com/vllm-project/vllm/pull/75688
   - Why: Attention-only adapters are the well-supported path. Expert adapters are not.

14. An adapter on the target can lower speculative acceptance. On Qwen3.6-27B, a math LoRA cut DFlash acceptance length from 5.84 to 4.96 and MTP from 5.27 to 4.92. Another PR measured little change with MTP on Qwen3.5-9B (0.967 to 0.968, and 0.945 to 0.929). No Inkling-2 DSpark plus LoRA acceptance figure was found. [S]
   - Source: https://github.com/vllm-project/vllm/pull/72992 ; https://github.com/vllm-project/vllm/pull/69126
   - Why: If the engine uses the stock drafter, re-measure acceptance with each adapter on. Output stays valid; only speed is at risk.

15. In llama-server the request adapter is set on the target context; the only adapter-setting call found in server-context.cpp uses ctx_tgt, so the drafter runs without it. The server reuses cached prompt tokens only when the adapter set matches; a user reports full re-reads when switching adapters on a slot. [S, source and issue read]
   - Source: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp ; https://github.com/ggml-org/llama.cpp/issues/32123
   - Why: Key our prompt cache by adapter. At 636 tokens/s reading, re-reading 50,000 tokens after a switch costs about 79 s [E: 50000/636].

16. Merge tools differ. mlx-lm fuse dequantizes, adds the delta, then re-quantizes at the same bits unless --dequantize is given. llama-export-lora dequantizes a quantized base and writes F16, but keeps BF16 tensors as BF16. The harness-hub pi merged Q8_0 file was made from the BF16 GGUF, and its card says the GGUF files were not re-evaluated. [S] So it probably carries the BF16 rounding loss above. [E, inference; file not inspected]
   - Source: https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/tuner/lora.py ; https://github.com/ggml-org/llama.cpp/blob/master/tools/export-lora/export-lora.cpp ; https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-GGUF
   - Why: Do not use published merged files as the quality reference. Use base plus separate adapter.

## Arithmetic

- Per layer, LoRA parameters: 32 x (q 2304+3072, k 2304+1024, v 2304+1024, o 3072+2304) = 32 x 17408 = 557,056.
- 24 layers: 13,369,344. 48 visits: 26,738,688 multiply-adds.
- Base q/k/v/o per visit: 2304 x (3072+1024+1024+3072) = 18,874,368. 48 visits: 905,969,664. Ratio 2.95%.
- F16 bytes read per token: 26,738,688 x 2 = 53.5 MB. At 72 tokens/s: 3.85 GB/s.

## Method of the local tests

CPU only, 2 threads. Delta = 2 x B x A (alpha 64 / rank 32). Error = rounded(W + D) - W - D.
"Projection" = <kept change, D> / <D, D>. The BF16 and F16 tests used q/k/v/o in layers 0, 12, 23.
The 4-bit grid is a simple min/max affine grid with groups of 64, not NVFP4.
When the 4-bit grid is made directly from BF16 weights plus delta (base not already on the grid), the projection stays near 1.0. The deletion comes from a base that is already on the grid.
A first BF16 run that also computed spectral norms was too slow; it was stopped and rerun without them.

## Other items read

- vLLM blog: each loop pass has its own KV and conv cache; DSpark reads the target at four layer visits. https://vllm.ai/blog/2026-11-20-inkling2-mini
- vLLM PR 59915 (Inkling 1): renaming alone gives wrong deltas where projections are fused; factors must be repacked. https://github.com/vllm-project/vllm/pull/59915
- SGLang PR 52730: adapters covering only some of q/k/v crashed or were skipped. https://github.com/sgl-project/sglang/pull/52730
- SGLang PR 40678: DSpark draft LoRA by dense merged copies, Qwen3 only, open. https://github.com/sgl-project/sglang/pull/40678
- llama.cpp issue 34019: fused 3D expert adapters from PEFT 0.22 fail to convert on Qwen4. https://github.com/ggml-org/llama.cpp/issues/34019
- mlx-lm PR 1538 (quantized adapters) was closed unmerged for lack of review capacity. https://github.com/ml-explore/mlx-lm/pull/1538
- Scale-QLoRA also reports 5.6% prefill and 24% decode latency for a run-time adapter, one run at one batch setting. https://arxiv.org/html/2609.04526v1

## Gaps

- No measured LoRA cost on an M4 Max, or for any Metal runtime on Inkling-2, was found. The per-token cost here is arithmetic.
- No task score or logprob test was run on merged BF16 or F16 weights. All merge-loss numbers of ours are weight-space only.
- No Inkling-2 DSpark acceptance figure with a LoRA was found.
- mlx-lm Inkling-2-Mini support (PR 2086) was open and unmerged when read. No Inkling LoRA test for MLX was found, and the mlx-vlm issue search failed.
- Most Inkling-2 LoRA fixes in vLLM and SGLang are open PRs. Their numbers are the authors' own, on NVIDIA GPUs.
- The expert adapter (nakranivaibhav) was not opened, so its delta size against the NVFP4 step is unknown.
- The loop behaviour in llama.cpp was read from source, not run. The delta-size test covers opencode and pi only, not the other four adapters.
