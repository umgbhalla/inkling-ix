# SGLang source family: Inkling / Inkling-2 issues and PRs

Agent notes, 2026-12-21. Scope: every Inkling-related issue and PR in sgl-project/sglang that GitHub search returned, plus PR #51926 (Inkling-2-Mini support, head ffc106df) and tracking issue #31359. Main focus: numerics, router NaN, KV slot bugs, determinism, conv state, and the loop.

Tags: [S] = primary source read (thread body, comments, review comments, or SGLang file:line). [M] = measured here (nothing was measured; this was a read-only pass). [E] = my estimate or derivation. [unverified] = a claim in a thread that nobody else in the thread confirmed. Numbers that a PR author measured on their own hardware are written as "[S] author-measured". They are not measured by us.

Raw dumps (body, comments, reviews, review comments) for 178 threads: /private/tmp/claude-501/s/418748911588/scratchpad/sglang-notes/raw/<N>.json

## 0. Method and coverage

- Searches [S]: 'gh search issues --repo sgl-project/sglang inkling --limit 300' returned 68 issues. 'gh search prs ... inkling --limit 300' returned 300 PRs, which hit the cap. Extra searches for inkling2, "Inkling-2", sconv, attn_res and dspark (limit 100 each) gave 461 unique threads in total.
- Filtered by title to Inkling/inkling2/tml/dspark/sconv/attn_res: 19 issues and 159 PRs. I added 8 related non-titled threads: #60060, #51102, #48150, #59142, #51990, #54052, #53571, #40504. All 178 were downloaded with gh (issue: body+comments; PR: body+comments+reviews+review comments via 'gh api pulls/N/comments').
- Read in full: everything in sections 1–6 below. Skimmed (first ~2K chars): parser, renderer, tool-call, cookbook, CI-only and multimodal PRs (listed in section 8).
- Limit hit: the PR search stopped at 300. Older Inkling (v1, 975B) PRs below the cutoff may be missing. The other keyword searches partly compensate.
- Also read SGLang source: scratchpad sgl/inkling2_moe.py:79-93, 220-250, 395-420 (file at ffc106df).

## 1. Model facts confirmed or added by these threads

| Fact | Source | Tag |
|---|---|---|
| Mini = 'Inkling2LoopForConditionalGeneration', 'model_type inkling2_loop', partially looped Inkling-2-Small. '--inkling2-loop-num-passes' / '--inkling2-loop-share-cache' work only with 'loop_config.is_varloop' | PR #51926 body https://github.com/sgl-project/sglang/pull/51926 | [S] |
| The fixed-loop Mini rejects both loop flags. TML-d24-varloop-research accepts them. The cookbook generator emitted '--inkling2-loop-num-passes 2' for Mini and the command failed config | PR #53676 https://github.com/sgl-project/sglang/pull/53676 | [S] |
| SGLang gsm8k (temp 0, 1319 q): fixed-loop Mini 94.01% on GB300, 93.93% on H200. Varloop 87.41% (MegaMoE). DSpark accept length 3.93–4.07 | #51926 body | [S] author-measured |
| NVFP4 MegaMoE zero-pads the 1152-wide intermediate to 1280 | #51926 body | [S] |
| Local window = the token plus 1,023 keys before it (1,024 total). SGLang's SWA pool keeps 'sliding_window_size - 1' = 1,023 keys behind the new token. The log line reads "window_1023 token usage" | #54027 https://github.com/sgl-project/sglang/pull/54027, #52751, #54910 log | [S] |
| Relative bias is learned only for distances 0..1023. Global-layer keys beyond that get no bias, so a split FA4 call (near window with bias + far plain causal) plus a merge of LSE states is mathematically equivalent | #57969 https://github.com/sgl-project/sglang/pull/57969 | [S] |
| Expert outer scale = 'amax[e] / outer_scale_denominator'. amax is a per-expert F32[128], denominator F32[1] | sgl/inkling2_moe.py:229-230, 407, 412 | [S] |
| Capped SwiGLU: gate/up are interleaved columns. 'gate*sigmoid(gate_uncapped)*up*gammas'. Caps are 'cap*tanh(x/cap)'. Route weights (gammas) multiply inside the activation | sgl/inkling2_moe.py:79-93 | [S] |
| The SiTU bound is |act| <= 4*25*route_scale. MegaMoE uses a static L2 activation scale '6*448/(4*25*route_scale)' | sgl/inkling2_moe.py:403-414 | [S] |
| MegaMoE requires MLP softcaps (4, 25) and the 'gate_up_interleaved' weight layout. Some DeepGEMM builds only know the 'inkling2' layout name | inkling2_moe.py:386,398; PR #58407 | [S] |
| Per-token NVFP4 activations use "4over6" scale selection | #50186 comments, #53370 | [S] |
| NVFP4 visit count: 44 input-quant launches at 8192 tokens = 44 NVFP4 MoE visits (layers 0–5: 6; core 6–17 ×3: 36; 18–19: 2). MXFP8 visits = 4 (layers 20–23) | #58082 https://github.com/sgl-project/sglang/pull/58082 + my count | [S]+[E] |
| Per-token projection count at bs=1: "20 QKVR projections at M=1 and 28 at M=3 per token, each 8600 x 2304", "48 WO projections 2304 x 3072", "96 grouped MoE GEMMs" | #56630 https://github.com/sgl-project/sglang/pull/56630 | [S] |
| My reading of 20/28: M=3 = local visits in passes 2–3 (24, three sources q/k/v from attn_res) + 4 global visits in non-looped layers 5 and 23 and in pass 1 of 11 and 17. This is consistent with refmath.md:83-85. 8600 = output width of the fused kvqr projection; its composition is not decomposed in the thread | derivation | [E] |
| lm_head BF16 matvec reads 926 MB (= 201024 × 2304 × 2 B) | #52751 comment by Woody-Hu | [S] (matches spec unembed 0.92 GB) |
| Mini dequantized fully to BF16 experts = 45.6 GiB (#53269 comment) / "49 GiB" (#52902) | threads | [S] (two numbers, not reconciled; GiB vs GB?) |
| Mini routed router: 128 experts. Inkling-2-Small: 384 experts, 48 layers, 40 NVFP4 + 8 MXFP8 layers, hidden 4608 | #53439, #59242, #56414 | [S] |
| Inkling (v1, 975B): 66 layers, 54 SWA(512) + 12 full, 256 routed + 2 shared experts, 6 short-conv streams | #57279 https://github.com/sgl-project/sglang/pull/57279 | [S] (different model; v1 threads about shared experts do not apply to Mini) |
| Inkling2 attention in SGLang is FA4-only on SM90+ ('assert serving_attention_backend == "fa4"'). Triton is used on ROCm and in the pre-Hopper PRs | #53366 https://github.com/sgl-project/sglang/issues/53366 | [S] |

## 2. Numerics and NaN

### 2.1 Router/gate renorm NaN (#51102, #38320) [S]
- https://github.com/sgl-project/sglang/issues/51102 (open). 'sigmoid_gate_topk_renorm' (Triton) computes 'sigmoid(active)/sum(...)' in fp32. If all selected logits are about -100, every sigmoid underflows to 0, giving 0/0 = NaN for all weights. A comment by BESzbing reproduces it on an RTX 4090 and adds that the production CUDA JIT 'inkling_gate_topk_renorm.cuh:167-185' also returns '[nan]*8' at -300. The reference '_logsigmoid_normalize' is fine.
- https://github.com/sgl-project/sglang/pull/38320 (open, stalled). Selection uses 'sigmoid(raw)+bias', but the weights use the UNBIASED raw logits. A large bias can therefore select experts whose sigmoid is about 0. The CUDA sigmoid '1/(1+exp(-x))' overflows exp at x=-100. A '1e-20' epsilon is not a valid fix: it zeroes the weights, and with 8 logits at -50 the weights sum to 0.1337 instead of 1. The non-fused path also loses accuracy through cancellation ('max+log(sum)' at max=-1e8 gives weights of 1 each instead of 1/8). Proposed stable form: 'm=max(min(x,0)); q=exp(min(x,0)-m)/(1+exp(-|x|)); w=q/sum q * route_scale * global_scale'. The denominator stays in [0.5, 8]. Kernel cost +1–3.6% [S author-measured H20]. Reviewer BBuf asks for B200 reruns and a replay of the original failing request, since the gate bug alone does not prove the cause of the production sampling assert.
- These threads describe Inkling v1 (256+2 shared, top-6). The same epilogue code serves Inkling-2's gate per the comment in #51102 [S]. refmath.md L25 already specifies the logsigmoid form, so our spec is the stable one.

### 2.2 Router NaN rows give out-of-range expert ids (#53875, #55900, #60178) [S]
- https://github.com/sgl-project/sglang/pull/53875, https://github.com/sgl-project/sglang/pull/55900 (approved by aarnetalman), and https://github.com/sgl-project/sglang/pull/60178 (closed duplicate).
- The router pads expert columns to a power of two with -inf. A NEGATIVE NaN (from inf-inf across split-K partials) sorts below -inf in the 'fpval_to_key' ordering. The row then picks padding columns and returns ids N..N+7 (384..391). The renorm reads up to 32 B past the buffer, giving memory faults on all 8 GPUs (MI300X/MI355X).
- On CUDA (B300), the router sigmoid returns the canonical +NaN, which sorts above every value, so ids stay in range by luck.
- 'selection == selection' did not catch the NaN on gfx950, so the guard tests the bits instead.
- The NaN rows were stale padding rows of a captured prefill graph (a short extend replays a larger bucket). Where they turn non-finite "is not proven".
- Fix: NaN maps to -inf before top-k (ties go to the lowest column) and padding gets key 0. A fully-NaN row routes to experts 0–7. Finite rows are bitwise unchanged [S author-measured].

### 2.3 Padding rows written into KV slot 0 (#46572) [S]
- https://github.com/sgl-project/sglang/issues/46572 (closed; fix PR #46577 not opened by me).
- Inkling v1 fused attention-prologue extend kernel, under full-graph prefill. 'T' = padded bucket and 'cu[B]' = real tokens. Padding tokens have 'out_cache_loc=0' and stale (possibly NaN) rows, and are stored into KV slot 0.
- SWA reads slot 0 for evicted positions ('clear_full_to_swa_mapping' sets them to 0). FA4 local attention loads 128-key blocks that can start up to 127 positions before the window. Masked score 0 × NaN = NaN, so the logits row is NaN.
- With 'SGLANG_OPT_USE_GUMBEL_SAMPLE=1' (default) the failure is SILENT: token 0 '!' is returned with NaN logprobs (1065/2000 NaN logprobs) [S author-measured].
- Page size 128 hides it because eviction is block-aligned. Fix: store only when 't < cu[B]'.

### 2.4 Short-conv int32 offsets (#56693) [S]
- https://github.com/sgl-project/sglang/pull/56693 (open). 'causal_conv1d.cuh' narrows row strides to 'int'. The Triton kernels form 't_off*stride' in 32 bits, and Inkling-2's '_sconv_prefill_kernel' forms 'rows*SX' and 'rows*D' in 32 bits. These wrap once '(T-1)*stride >= 2^31': illegal memory access at T=349,526 for width 6144 (RTX 5090) [S author-measured].
- The Inkling-2 CUDA sconv already uses 'int64_t(src)*p.sx' ('inkling2/sconv.cuh:211').
- Threshold for us [E]: a [T, 2304] bf16 tensor wraps at T >= 932,068. A [T, 8600] fused qkvr row buffer wraps at T >= 249,709, which is BELOW our 512K target context if one prefill chunk ever spans it. Use 64-bit offsets everywhere, or cap the chunk size.
- Related: #54052 https://github.com/sgl-project/sglang/issues/54052. The vendored FlashAttention copies lack upstream int32-offset fixes and '_clamp_local_window' [S].

### 2.5 Misaligned vector loads in decode conv (#60060, #60070) [S]
- https://github.com/sgl-project/sglang/issues/60060 and https://github.com/sgl-project/sglang/pull/60070. 'fused_causal_conv1d_update_decode' loads bf16x2 pairs. Dispatch checked only 'stride(-1)==1', so channel-contiguous views with an odd offset or odd outer stride crash with 'cudaErrorMisalignedAddress' on A100 [S].
- Fix: gate on 'data_ptr()%4==0' and even outer strides, and fall back to Triton otherwise.

### 2.6 Quantized-expert dequant and layout traps [S]
- Outer scale applied as its reciprocal on the pre-Hopper BF16-expansion path. Fixed inside https://github.com/sgl-project/sglang/pull/53269 (commit 1 text) [S].
- Quant metadata precedence: config.json carries a generic '{"quant_method":"modelopt","quant_algo":"NVFP4"}', while 'hf_quant_config.json' carries the full 'inkling2' precision metadata. SGLang read config.json first, picked ModelOpt NVFP4 and failed. Workaround: '--json-model-override-args '{"quantization_config":null}''. https://github.com/sgl-project/sglang/issues/50583 (closed) [S].
- w13 interleaved vs '[gate||up]': online FP8 on the Triton runner read interleaved rows as concatenated, giving 3.7 bits/byte instead of 0.51. Four separate places decided the layout, and they drifted apart. https://github.com/sgl-project/sglang/pull/56081 (Inkling v1) [S]. Same class: #53571, where the SM120 CUTLASS MXFP4 preprocessing assumes GPT-OSS row parity and the 1.702 SwiGLU constant [S].
- FP16 exactness: "NVFP4 values without the outer scale are exact in FP16". The ROCm FP16 MMA path scales the tile by 2^14 to keep FP16 subnormals, then scales back once. Results are bitwise equal to the BF16 path. https://github.com/sgl-project/sglang/pull/54500 [S]. My check [E]: e2m1 (≤2 significant bits) × e4m3 (≤4 bits) ≤ 6 significant bits, so the product fits both fp16 and bf16 mantissas exactly. Range: smallest e4m3 subnormal 2^-9 × 0.5 = 2^-10 and largest 448×6 = 2688, both inside fp16 normal/subnormal range. So the per-block product dequant is exact in fp16 and in bf16, and only the amax/denominator outer scale rounds.
- Integer e4m3 scale decode is bitwise equal to torch 'float8_e4m3fn -> float16' for all 256 codes. https://github.com/sgl-project/sglang/pull/54496 [S]. Software FP32→E4M3 RNE in Triton is bit-exact vs torch on about 4.8M values (#53790) and on SM80 (#54031) [S].
- SM120 low-M NVFP4 GEMM "rounds raw FP32 MMA accumulators to BF16 before outer rescaling to preserve exact baseline NVFP4 numerics". The 16-element absmax reduction is seeded with 0.0f for NaN parity. https://github.com/sgl-project/sglang/pull/53370 [S]. This matches refmath Q3's "SM120 double rounding" note.
- The SM120 grouped path's "original low-M reciprocal calculation can produce different bits for tiny finite inputs", so two SGLang paths on the same GPU differ in bits. https://github.com/sgl-project/sglang/pull/58082 [S].
- MXFP8 GEMM on SM12x: "exact mxf8f6f4 MMA accumulation with FP32 top-8 reduction rounded to BF16" (#53369) [S].
- The AITER path requantizes NVFP4 to MXFP4 and MX-quantizes activations. GSM8K -0.98 pt, NLL +0.0028/text (+3.4 se) [S author-measured, #55901]. It is a lossy port: L4 for us.

### 2.7 Sensitivity of this checkpoint (important for our accuracy gates) [S]
- Two identical teacher-forced passes on the same SGLang server differ by 0.015 mean |Δlogprob| per token. Any config change moves it by about 0.03. Between two runs of the SAME build, 400–800 of 1,319 gsm8k items differ. https://github.com/sgl-project/sglang/pull/57969 [S author-measured, SM120].
- Switching the BF16 GEMM backend alone ('--bf16-gemm-backend torch' vs default) gives decode logprob diff mean 0.1748, max 0.3927, and top-1 agreement 18/20. https://github.com/sgl-project/sglang/pull/53299 [S author-measured, RTX PRO 6000].
- MXFP8 KV vs BF16 KV: greedy outputs diverge on 8/8 32K prompts at token 4–70 (median 20), each time at a near tie (p 0.3–0.55). gsm8k is unchanged within noise. Two BF16 starts give identical tokens 8/8. https://github.com/sgl-project/sglang/pull/53306 [S author-measured, H200].
- Consequence: greedy-token equality is a useless gate for L4 changes. Use teacher-forced KL/NLL on a fixed corpus. SGLang without '--enable-deterministic-inference' is not a bit-stable anchor (see section 4).

## 3. KV cache, conv state, graph replay

- Verify scratch rows: after #57830, a padded request in the test table got scratch row -1 instead of sink row 0, so the conv-window scatter read out of bounds and corrupted the CUDA context. https://github.com/sgl-project/sglang/issues/57881 and https://github.com/sgl-project/sglang/pull/57882 [S].
- Request-unit verify scratch: writers and commits must use the same row mapping. Padded rows go to sink row 0. Offsets are 64-bit. Fused 16-byte window stores require 16-byte aligned base, row, step and window strides. https://github.com/sgl-project/sglang/pull/57181 (merged) [S].
- Breakable prefill graphs: 'init_forward_metadata' allocated new tensors on every call, so a replay read freed capture-time buffers. The faulting kernel was 'inkling2_sconv::sconv_kernel'. https://github.com/sgl-project/sglang/pull/58881 [S]. The same PR notes that MXFP8 layers differ by rounding when the row count changes, in eager mode too (batch-shape dependence) [S].
- Draft-extend graph capture: 'extend_prefix_lens' is None in the conv backend. https://github.com/sgl-project/sglang/issues/35039 [S].
- KV sizing: multi-layer EAGLE omitted the draft pools from the budget, causing OOM on the 8th draft pool. https://github.com/sgl-project/sglang/issues/31588 [S]. DSpark hybrid draft KV is charged at full context for window layers. https://github.com/sgl-project/sglang/pull/58967 [S].
- MXFP8 KV on H200: 1.65× tokens, not 2×. The BF16 prefill workspace is about 13.8 GB (15% of budget). Decode works only through the relative-bias decode kernel that reads MXFP8 pages. https://github.com/sgl-project/sglang/pull/53306 [S].
- The kv_indices buffer is sized tokens × max_kv_len int64 = 4 GiB at 1M context, which pushes AMD Triton loads off the buffer-load path. https://github.com/sgl-project/sglang/pull/60150 [S].
- Long-KV verify: one long request dominates split-KV. Fix: per-request split counts and FP64-reference tests at 262,144/262,145/524,288/524,289 keys. https://github.com/sgl-project/sglang/pull/58953 [S].
- HiCache checkpoint pruning made a determinism test's cache-hit expectations wrong. https://github.com/sgl-project/sglang/pull/53891 [S].
- Disaggregated (PD) decode radix cache admits Inkling: only full-attention KV is matched, and the SWA tail is re-sent. KL 0 test. https://github.com/sgl-project/sglang/pull/49343 [S].
- FA4 extend 'CUDA_LAUNCH_INVALID_CONFIG' after a long cached prefix (431 new on 31,232 cached) on GB10. Not reproduced by two other GB10 owners. The 64×128 rel-bias variant uses 99,328 B of the 101,376 B smem limit. https://github.com/sgl-project/sglang/issues/54910 [S] (cause unknown).
- route_metadata dynamic smem is about 36 B/id. It overflows GB10's 101,376 B above 2,753 ids at 384 experts, or 5,009 ids at 128 experts (Mini, 626 tokens at top-8). https://github.com/sgl-project/sglang/issues/53439 [S].

## 4. Determinism and batch invariance

- '--enable-deterministic-inference' on ROCm for Mini/Small (merged https://github.com/sgl-project/sglang/pull/54044):
  - The unified extend kernel returns LSE.
  - Decode runs as a one-token extend with the window rail padded to absolute tiles, so decode sums keys in the same tiles and order as prefill.
  - One kernel configuration for every batch size: no split-K by row count, no split norm, no 128-row k-group path, no AITER wo_ud, no fused route.
  - Decode-only fused kernels are off.
  - Result: KL < 1e-9 between prefill, prefix hits and decode.
  - Turning off any single gate gives KL 1.5e-4 to 5.8e-3 [S author-measured MI350X]. Table: expert GEMM tiles 1.5e-4; BF16 partial sums 4.0e-3; routed decode epilogue 4.4e-3; AITER wo_ud 5.0e-3; fused router 5.8e-3; 128-row k-group 5.8e-3.
  - The same PR series makes all-reduces sum gathered inputs in rank order (#52751) [S].
- Marlin MoE is not run-to-run deterministic on sm_90+, for two reasons: atomic adds (varies at decode) and 'moe_align_block_size' token order from atomic counters (varies at prefill). The deterministic flag does not reach it. Sorting each expert's tokens and disabling atomics gave 48/48 identical. Cost 23.8 to 23.4 tok/s. https://github.com/sgl-project/sglang/issues/48150 [S author-measured, Inkling-Small NVFP4 on DGX Spark].
- TP>2 all-reduce with 8 NCCL tree channels: a row's bits depend on its offset and the buffer size. A 1-channel all-reduce is invariant but costs 40–67% throughput. TP=2 cannot reveal this because a+b = b+a. https://github.com/sgl-project/sglang/issues/59142 [S]. Not applicable to our single-GPU engine, but the same principle applies to any multi-partial reduction whose partition depends on batch size.
- AITER stage-2 MoE accumulates atomically, so outputs "are not bitwise identical run to run" (#55901). Split counts that change with batch change the FP32 summation order: within 2e-3 of fp64, "not bitwise by design" (#54502) [S].
- Dual-stream MoE in-place race: the shared and routed branches read and write the same tensor across streams. Inkling passes 'inplace=False', so it is safe there. https://github.com/sgl-project/sglang/issues/51990 [S].
- Fused loop-controller Triton path: 98.7–99.8% bit-exact BF16 vs baseline. 'tanh.approx.f32' vs libdevice tanh is 99.74–99.77% bit-exact. Disabled under batch-invariant mode. https://github.com/sgl-project/sglang/pull/56012 [S].
- SM12x fused attn_res+RMSNorm and loop controller (#53299): matches the baseline arithmetic exactly in kind:
  - RMSNorm uses '__fdiv_rn(v, 2304.0f)'.
  - AttnRes source statistics multiply by the reciprocal '1.0f/2304.0f'.
  - AttnRes applies the post-sum 'inv_sum' scaling.
  - But it is only 1–2 BF16 ulp close, not bitwise.
  https://github.com/sgl-project/sglang/pull/53299 [S]. These are precise rounding points for refmath/cspec (GAP-MOD-01).

## 5. The loop (cross-pass messages) and attention residual

- 48 cross-pass decode sites per step. Upstream launches 5–7 kernels per site: 824 µs/step on B200, about 16% of b1 decode. Fusing to 3–4 kernels gives 447 µs, TPOT 5.018 to 4.675 ms at 4K context, Mini TP1 on B200 (199.3 to 213.9 tok/s). '_controller_down' drops to 5 CTAs on 148 SMs at T=32. https://github.com/sgl-project/sglang/pull/56012 [S author-measured].
- Controller mix JIT specializations: the 'COLS' constexpr per tile count caused compile churn. Fix: runtime 'TILES', keeping static paths for single-tile and MLP. 8192-token MLP SASS is identical. https://github.com/sgl-project/sglang/pull/58434 [S].
- Hopper attn_res+RMSNorm fusion: on Small, 96 'AttnResFwdKernel' calls + 114 RMSNorms are about 13% of the step. Mini was EXCLUDED on SM90 "because half of its seams are in the looped passes that mix in messages, which this kernel doesn't cover". https://github.com/sgl-project/sglang/pull/56414 [S].
- CUDA 'attn_res' + RMSNorm epilogue fused (no FP32 intermediate). https://github.com/sgl-project/sglang/pull/58372 [S]. ROCm single-read attn_res: the 2-pass kernel read each source row twice, so N sources cost 4N+2 serial block reductions. https://github.com/sgl-project/sglang/pull/55905 [S].
- Loop message bank fell back to the torch eager 'attn_res_ref' when FA4 was unavailable. Routing it through the fused kernel: A100 TPOT 18.07 to 15.17 ms. https://github.com/sgl-project/sglang/pull/53269 [S].
- Small/Mini hidden width W=2304 for Mini vs 4608 for Small (#56012, #56414) [S].

## 6. Performance data points (other hardware, author-measured, not ours)

| Setup | Number | Source |
|---|---|---|
| Mini TP1 B200, b1 4K ctx | TPOT 5.018 ms (199 tok/s); 4.675 ms with fused controllers | #56012 [S] |
| Mini TP4 MI350X | TPOT 5.62–5.64 ms c1 2048/512 | #52751, #54027 [S] |
| Mini TP1 H200 MXFP8 KV, 32K×64 | full-batch decode 1,564–1,575 tok/s | #53306 [S] |
| Mini A100 80GB, Triton attn, BF16 experts | TPOT 18.0–18.93 ms c1; 15.17 ms with fused loop bank | #53269 [S] |
| Mini A100, Marlin experts | TPOT 11.39 ms c1, 408 tok/s c8 | #54031 [S] |
| Mini 2×RTX 3090 TP2 no P2P | about 75 tok/s single stream (PCIe4) | #53790 [S] |
| Mini 2×RTX 3080 20GB TP2, Marlin | TPOT p50 14.0 ms | #53269 comment [S] |
| Mini gfx1151 Strix Halo (unified LPDDR5X; closest analogue to a Mac) | 20.29 to 27.82 tok/s bs=1 with GEMV paths; NVFP4 expert GEMM = 40.2% of a 48.86 ms step, attention 2.5%; expert GEMM ran at 77.9 GB/s vs 175.8 GB/s for a lm_head matvec | #56630, #52751 comment [S] |
| Mini RTX PRO 6000, DSpark+MXFP8 KV | TPOT 3.65–4.19 ms (simulated accept 3) | #53370 [S] |
| MXFP8 MoE low-M per layer | 63.9 µs at 1 token to 702.9 µs at 64 tokens (RTX PRO 6000, cold weights) | #53369 comment [S] |
| qkvr 3-source stacked GEMM wastes 2/3 of FLOPs | 3-slice gives 1.56–3.2× at M≥1024 | #59243, #53342 [S] |
| Mini e2e test single B200 | gsm8k 0.93, DSpark accept 3.64 | #53532 [S] |

Notes [E]: the gfx1151 profile is the most Mac-like datapoint (unified memory, small-M GEMV-bound). It shows that expert GEMMs tuned for big GPUs run at about 44% of achievable bandwidth on a 1-row decode, and that 16-row MMA tiles for 1-row experts waste bandwidth. That points our ix-kernels expert path to GEMV-style one-routed-row schedules.

## 7. Spec-relevant consequences (for ix modules)

- ix-numerics / ix-kernels: router weights by the stable log-domain form. NaN-safe top-k: canonicalize NaN to -inf, and give padding a key below every real value. 64-bit offsets. Aligned-vector gating. Padding rows never stored.
- ix-kv: a sink row/slot for padding that is never read as a real key, or read only with masked contributions skipped rather than multiplied by 0. Window = 1024 keys including self. The verify-commit mapping must use the same rows on the write and commit sides.
- ix-weights: read 'hf_quant_config.json' (quant_method inkling2), not config.json's generic declaration. outer = amax/denominator. w13 interleaved. One layout decision point.
- ix-bench: SGLang as the B3 "official numerics anchor" only with '--enable-deterministic-inference' and a pinned backend set. Otherwise its own run-to-run noise (0.015 mean |Δlogprob| teacher-forced) and backend noise (about 0.17 on decode) exceed many L4 effects we want to measure.
- ix-plan: thresholds in SGLang are batch/length dependent (MegaMoE min tokens 64 for NVFP4 vs 1 for MXFP8; MegaMoE min batch 2; 3-slice qkvr from M≥1024 or 256; SM90 grouped prefill ≥1024 tokens; compact decode ≤256 tokens). This confirms length-aware plan selection. But every threshold switch changes bits unless kernels are batch-invariant (#54044 shows each switch costs KL 1e-4..6e-3).

## 8. Threads opened but only skimmed (serving-side, parser, cookbook, CI, multimodal, platform enablement)

Parser/renderer/tool-call: #33181, #43145, #43658, #33028, #41963, #50237, #50522, #50590, #51231, #51301 (Inkling2 uses the TMLv0 chat format with native tokenizer 'H200kBaseChatTokenizer'; audio specials reserved; ResponsesRequest reserves 2-token BOS/EOS headroom [S]), #52845, #53450, #55176, #55255, #56033, #57879, #46020, #50837.
Multimodal: #40897, #31976, #50708, #53531, #57224, #31557, #31857, #55156.
Cookbook/doc: #50185, #51040, #51927, #51930, #51953, #52042, #53676, #57461.
CI: #53277, #53461, #53462, #55128, #53891.
Platform enablement and perf (ROCm/AMD gfx942/950, NPU, XPU, SM12x, TPU): #41928, #50187, #51540, #52726, #52727, #52728, #52751, #52902, #53100, #54041, #54369, #54370, #54493, #54494, #54495, #54497, #54499, #54504, #55013, #55587, #55901, #55903, #55907, #55927, #58804, #58953, #58964, #58965, #59273, #59339, #59342, #59340, #59394, #59429, #59446, #59587, #60153, #60155, #60162, #60177, #60179, #42670, #42677, #57279, #45420, #51896, #53805, #53844, #53363, #53364, #53370, #53371, #54307, #54394, #55606, #55781, #57577, #57622, #58396, #58407, #58409, #59242, #51963, #53402, #53710, #49343, #31372, #51838, #56999, #57575, #57576, #58882, #58883, #60154, #33134, #53439.

## 9. Unknowns left open
- Where padded rows in captured prefill graphs first turn non-finite (#55900 says "not proven"; #46572 says stale static-buffer data).
- Whether the #38320/#51182 stable renorm landed on main. Both were open/closed-in-favor at read time; #51102 is still open.
- Cause of #54910 (GB10 FA4 launch config).
- The exact composition of the 8600-wide kvqr projection (#56630 states only the shape).
- 45.6 GiB (#53269 comment) vs 49 GiB (#52902) for BF16-expanded experts: unit mismatch is likely, not verified.
