# Papers + community notes (source family: papers-community)

Collected 2026-12-21. Tags: [S] primary source read (link given), [M] measured on this machine (none here: no benchmarks run), [E] estimate, [unverified] claim by a third party not checked.
Local copies of the fetched papers and pages (untrusted data) are under /private/tmp/claude-501/s/418748911588/scratchpad/papers-community/.
Gaps touched: GAP-SPD-01..04, GAP-SRC-01, GAP-SRC-02, GAP-COM-06.

---

## 1. Looped-transformer KV / serving papers

### 1.1 arXiv 2611.13378: Looping Deeper Without Growing the KV Cache (Looped CED)
https://arxiv.org/abs/2611.13378 (HTML read: abstract, section headings, 3.2, 5.4)
- [S] Loops the *encoder* of a causal encoder-decoder. Cross-round KV sharing is lossless **only because** the loop is trained under stochastic recurrence depth, which induces a fixed point ("training the encoder loop under stochastic recurrence depth induces a fixed-point equilibrium where every round losslessly shares the last round's KV cache").
- [S] 552B DeepSeek-V4.1-Flash looped 8 rounds on 4xGB200: per-round KV cannot fit one 128K request; Looped CED holds 36.8x less KV/token, 3.6x throughput at 8K prompts.
- Design relevance: Inkling 2 Mini Base is **not** varloop (is_varloop=false) and was trained at 3 passes only (TM blog, see 3.1). The precondition for lossless last-round sharing is absent. Our ix-kv must keep 48 separate KV/conv slots for Base; share-cache stays an experiment flag with a quality check, never a default.

### 1.2 arXiv 2611.07211: Not All Loops Cost the Same (LoopDuet)
https://arxiv.org/abs/2611.07211 (abstract + skim)
- [S] Training-free, phase-dependent loop budgets (separate prefill vs decode depth) on Huginn/Ouro in vLLM; +19% throughput at matched accuracy on HotpotQA; queue-age controller adjusts prefill depth.
- Relevance: needs a model that tolerates variable depth. Not applicable to Base (fixed 3). Applicable only to TML-d24-varloop-research. Low priority for ix-plan.

### 1.3 arXiv 2610.35556: LoopFold
https://arxiv.org/abs/2610.35556 (abstract)
- [S] Trained predictor + corrector to start later loops before earlier ones finish; 1.4B models; 46% lower decode latency vs 9-loop vanilla. Needs training of new components. Not applicable to a frozen Base without training. Background for GAP-SPD-03.

### 1.4 arXiv 2609.29812: FlashLoop
https://arxiv.org/abs/2609.29812 (abstract, intro, section list)
- [S] Training-free: (a) token-sparse updates (reuse hidden+KV of "converged" tokens in later loops), (b) loop-aware sparse attention using previous loop's key-importance, (c) KV-residual quantization (store base KV + low-bit residual between adjacent loops). Claims "lossless accuracy", up to 1.64x e2e and 6x KV reduction on Ouro/Huginn-style models.
- [S] Motivating number: Ouro-2.6B 4 loops, 32K prompt prefill 27 s vs 3 s for Llama-3.1-8B on A100; Ouro KV 48 GiB vs 4 GiB.
- Relevance: (c) is the one idea that maps onto Inkling's 3-pass core KV without retraining: pass-2/3 K/V stored as quantized residual against pass-1 (or previous pass) K/V. Not verified on Inkling. Lossy (approx mode only, never C-mode). "Lossless" in the paper means benchmark accuracy, not bitwise.

### 1.5 arXiv 2607.15456: Looped Latent Attention (LLA)
https://arxiv.org/abs/2607.15456 (abstract, intro, contributions)
- [S] Per-token/layer/head K/V across loops is a short low-rank trajectory; post-training SVD+distilled codec; per-head LLA beats head-axis MLA, cross-layer sharing, KV quantization and final-loop reuse at matched budget on Ouro-2.6B-Thinking, Huginn-3.5B.
- [S] Key negative result: **"final-loop reuse buys the same 4x reduction for free yet collapses GSM8K generation to zero"** on their controlled swap. The loop cache is "low-rank but not safely collapsible to a single state".
- Relevance: independent evidence (on other looped models) that naive cross-pass KV sharing is unsafe on a checkpoint not trained for it. Supports SGLang refusing share-cache for non-varloop. Possible future approx-mode codec for core-pass KV; needs distillation (training), so out of scope for v1.

### 1.6 arXiv 2611.35712: Looped Transformers: Architecture, Training, and Inference (survey)
https://arxiv.org/abs/2611.35712 (abstract)
- [S] Survey; main claim: "reductions in recurrent computation do not necessarily translate into practical efficiency gains". No Inkling-specific data found by text search.

### 1.7 Inkling-specific arXiv papers (found by arXiv API search "Inkling")
- **2612.10513 LoopSeer: Budgeted Forest Verification for Looped MoE** https://arxiv.org/abs/2612.10513 [S, sections 1-4 skimmed]
  - [S] Evaluated on Inkling 2 Mini (R=3) and TML-d24-varloop-research (R=2..5) with the built-in MTP/DSpark head ("reading 4 feature layers") and DFlash-2.
  - [S] Three obstacles named: (1) drafter feature layers calibrated at one loop count drift when R changes; (2) wide trees stall once expert loading cost outweighs extra accepted tokens; fixed verify budget T caps expert traffic, and verification latency is then "nearly invariant to draft topology"; (3) **ShortConv sibling corruption**: Inkling interleaves width-4 causal short convolutions; flat tree-verify buffers mix sibling tokens into a node's conv window and corrupt logits. Fix: each node gathers its conv window along its root-to-node path ("path-only ShortConv").
  - [S] Table 1 (single request, GPU not restated in what I read): Inkling 2 Mini R=3 + MTP: AR 150.5 tok/s -> LoopSeer 315.0 tok/s, 3.58 tok/step, 2.09x. varloop R=3 + DFlash-2: 2.21x, 3.71 tok/step.
- **2611.29092 One Million Tokens in 20GB: 2-bit SRFT KV for Looped MoE on Apple Silicon** https://arxiv.org/abs/2611.29092 [S, abstract + sections I-II]
  - [S] On a 32 GB Apple M6 Mac mini (150 GB/s): stock oMLX allocated **unbounded KV for all 48 visits** instead of ring buffers for the 40 sliding visits: 6.05 GiB KV at 32K, OOM around 64K. Fixed upstream as oMLX PR #5512 [unverified].
  - [S] Architecture claims: NoPE (no rotary); position via width-4 short convs + additive relative bias of extent 1024 + query-dependent sink; unit-RMS value norm. "1,024-token banded relative bias whose tail is identically zero" -> global visits split into far prefix [0, N-1024) (no bias) and exact recent window [N-1024, N) + sink, merged by online LSE.
  - [S] 2.0625 bits/coord SRFT+Lloyd-Max on the far prefix of the 8 global visits; Metal kernel 73.4 GB/s; 17.09 tok/s at 256K, 13.81 at 512K, 9.52 at 1,048,576 tokens, 19.49 GiB peak. Global bf16 KV is 32 KB/token (8.2 GiB at 256K).
  - Relevance: direct design input for ix-kv long-context approx mode and for the length-aware planner (far/near split is exact-friendly: the near window stays bf16). Need to check "tail identically zero" against refmath relative-bias definition before relying on it.
- **2611.37142 Towards One-Loop Inference for Looped LMs** https://arxiv.org/abs/2611.37142 [S abstract + Inkling passages]
  - [S] Affine predictor maps loop-1 state to late state; "applying Inkling's final loop to a predicted state raises correct answers from 77 to 115 / 128" on a synthetic 3-hop task. Their "Inkling 2 Mini" is the **variable-loop research checkpoint** (they say so). Training-light (affine fit on 72 questions). Interp/tangent material for ix-interp; not a v1 serving path.

## 2. Speculative decoding papers

### 2.1 arXiv 2601.11580: Speculative Decoding: Performance or Illusion?
https://arxiv.org/abs/2601.11580 (sections 1, 3, 5, 7, 8 skimmed)
- [S] vLLM, Llama3.1-8B, Llama3-70B, Qwen3-8B, GLM-4.5-Air; n-gram, EAGLE/EAGLE-3, draft model, MTP; 3 draft tokens/step; n-gram prompt_lookup_min=3, max=7.
- [S] **Lossless in theory, not in practice**: Table 1 shows mean generation length on ShareGPT changes with batch size and SD variant even at temperature 0 (e.g. Llama3.1-8B bs=8: 722 no-SD vs 676 n-gram).
- [S] Verification dominates execution; n-gram drafting <2% of time; EAGLE drafting 12-20% at bs=1.
- [S] n-gram beats EAGLE/EAGLE-3 on InstructCoder (code editing) for 8B models; on GPQA reasoning n-gram 1.50-1.58x; acceptance grows with sequence length for n-gram faster than for EAGLE-3.
- [S] Different methods win at different positions; adaptive combination reaches 4.9x upper bound (simulated).
- Relevance: GAP-SPD-01 prior (code/edit workloads favour n-gram); exactness ladder: greedy SD must be tested bitwise vs non-SD (trap T9).

### 2.2 MoE-specific SD cost (GAP-SPD-04)
- **arXiv 2609.22156 The Limits of Speculation: Bounding SD in MoE** https://arxiv.org/abs/2609.22156 [S]
  - [S] Target **Qwen3-Coder-30B-A3B (128 experts, top-8: same routing fan-out as Inkling)**, EAGLE-3 head, A100 80GB bf16, vLLM, B=1, T=0.7, SpecBench 560 q, K=1..10, 925,752 rounds.
  - [S] Verify time model T = beta0(m) + alpha(m)*U_bar + c*L_ctx; U_bar = layer-averaged unique experts in the verify microbatch. U_bar alone OOS R^2 0.787; +L_ctx -> 0.856; categorical-by-m form R^2 0.999. alpha at K=8 ≈ 0.264 ms/expert, c ≈ 1.10e-3 ms/token, beta0 ≈ 4.94 ms.
  - [S] Oracle speedup plateaus at ~2.34x for L_max ≥ 6; mean accepted ≈ 2.1; oracle deliberately caps draft length to avoid expert cost of low-probability tokens. Locally optimal rule: stop drafting when marginal cost / marginal expected accepted crosses a constant slope.
  - [S] New-expert count per extra token ~2.7-3.3 per layer in their traces (Appendix B).
- **arXiv 2506.20675 Utility-Driven SD for MoE (Cascade)** https://arxiv.org/abs/2506.20675 [S intro]: MoE verification moves 2-3x more data; static-K n-gram on Mixtral gives up to **1.5x slowdown**; every workload slowed for at least one K. Cascade test-and-set + backoff limits slowdown to 5%.
- **arXiv 2607.12696 EcoSpec (Less Experts, Faster Decoding)** https://arxiv.org/abs/2607.12696 [S abstract/intro]: "expert scattering"; select tree nodes by marginal new experts; up to 1.62x on Qwen3-235B, 1.50x GPT-OSS-120B, 1.47x DeepSeek-V3.1; lossless (verify rule unchanged).
- **arXiv 2609.22471 Expert Coactivation (Apple)** https://arxiv.org/abs/2609.22471 [S abstract]: router design (training) to raise coactivation; +21% throughput. Training-time only; not applicable to frozen Base.
- Community number for Inkling itself: goethe.sh blog https://www.goethe.sh/blog/inkling-2-mini-optimised-kernels [unverified]: "8 of 128 for one token, about 52 for 8 tokens and 112 for 32". **[E] These equal 128·(1−(15/16)^n) exactly (51.6, 111.8), i.e. the independent-uniform-routing formula.** Either routing is close to independent-uniform or the numbers were computed, not measured. Treat as an upper-ish prior only; GAP-SPD-04 still needs routing captures on Base.

### 2.3 Drafters
- **DSpark arXiv 2607.05147** https://arxiv.org/abs/2607.05147 [S]: DeepSeek-AI + PKU. Semi-AR: parallel backbone + light sequential (Markov/RNN) head; confidence head estimates prefix survival; hardware-aware prefix scheduler picks verify length per request from engine throughput profile SPS(B). Accepted length vs DFlash +16-18%, vs Eagle3 +27-31% on Qwen3-4/8/14B. Production V4: 57-85% faster per-user at matched throughput vs MTP-1.
  - [S local] SGLang dspark.py has VanillaMarkov / GatedMarkov / RNNHead variants (dspark.py:160-417) and a confidence head with sigmoid temperature (dspark.py:436-496).
  - [S local] Inkling feature taps: target layer ids must be sorted unique visits **ending with sentinel = num_visits (48) = post-final-norm hidden state** (inkling2.py:493-505). Third parties report the taps are [5, 23, 41, 48] (TandemEngine doc, [unverified]). LoopSeer says the head reads 4 feature layers [S].
  - [S local] **Attention sliding window convention changes with the spec algorithm**: get_attention_sliding_window_size returns window if DSPARK else window−1 (inkling2.py:507-509). Our engine must pin which convention the target uses in each mode (trap T4).
- **DFlash arXiv 2602.06036** https://arxiv.org/abs/2602.06036 [S]: block-diffusion drafter; target hidden states from several layers concatenated, projected, injected as K/V into every draft layer; >6x lossless on Qwen3-8B; 2.5x over EAGLE-3. Community DFlash2 for Inkling: incoai/Inkling-2-Mini-DFlash2 (5 layers, block 8, ~0.99 GB) per TandemEngine doc [unverified].
- **P-EAGLE arXiv 2602.01469** https://arxiv.org/abs/2602.01469 [S abstract]: parallel multi-token EAGLE; 1.10-1.36x over EAGLE-3 in vLLM on GPT-OSS-120B/20B and Qwen3-Coder-30B (MoE).
- **SuffixDecoding arXiv 2411.04975** https://arxiv.org/abs/2411.04975 [S]: suffix trees over prompt + previous outputs; adaptive length; up to 5.3x on agentic (SWE-Bench, AgenticSQL), 2.8x over EAGLE-2/3, 1.9x over Token Recycling; hybrid fallback when suffix score < tau; tau ≈ fallback's mean accepted works for mixed workloads. Llama-3.1-8B, H100, bs=1. Weak on open-ended Spec-Bench (they include it as a stress test).

## 3. FlashAttention-4 and FP4 attention

### 3.1 arXiv 2603.05451 FlashAttention-4
https://arxiv.org/abs/2603.05451 (sections 3.1.3 + conditional rescaling read)
- [S] Blackwell bottleneck is MUFU exp (16 ops/clk/SM vs 8192 MMA ops/clk/SM on B200). FA4 emulates 2^x on FMA units for 10-25% of entries: Cody-Waite range reduction + degree-3 polynomial (Sollya). Degree-3 max rel err 8.77e-5 at fp32 but within 1 bf16 ulp of MUFU on 99% of inputs.
- [S] **Conditional rescaling**: rescale O only when m_new − m_old > tau, tau = log2(256) = 8.0; final normalization corrects using tracked stats. Exact in real arithmetic, changes rounding.
- [S] 1613 TFLOP/s bf16 on B200 (71%); 1.3x cuDNN 9.13; CuTe-DSL, 20-30x faster compile.
- Relevance: SGLang Inkling prefill uses FA4 (refmath.md:259). For our Lean/C-mode: FA4 softmax is not bitwise-reproducible against naive softmax (poly exp on a subset + skipped rescales). The C-mode CUDA anchor must record which backend produced dumps; tolerance-based, not bitwise. The "lazy rescale with threshold" idea maps to Metal (2611.29092 uses "Block-8 lazy exp2 rescaling"). Apple GPU exp throughput ratio vs FMA: unknown (not measured).

### 3.2 arXiv 2609.04105 Hardware-Aware FP4 FlashAttention-4
https://arxiv.org/abs/2609.04105 (abstract + section list)
- [S] FP4 tensor cores alone do not speed attention; softmax->P conversion is on the critical path. "Direct-P" maps scores directly to FP4 probability codes for **non-causal** inference: up to 2.13x bf16 forward on GB200. Causal path is for training (FP8 grads). "Every tested MXFP4 probability/value training trajectory diverges."
- Relevance: low for us. Causal decode/prefill is what we run; Direct-P is non-causal (ViT tower could use it, but Apple GPU has no FP4 MMA). Lesson: FP4 P/V is numerically fragile; do not quantize P or V to 4 bits in any mode that claims near-exactness.

## 4. Primary Thinking Machines sources

### 4.1 TM blog "Introducing Inkling 2 Mini" (Nov 20 2026) https://thinkingmachines.ai/news/inkling-2-mini/ [S]
- 26.4B total, 3.4B active, 5.4B "weight activations per token to account for looping". Decoding-speed chart ceiling assumes 614 GB/s, **BF16 weights**, batch 1, including repeated reads across loops.
- 4 blocks of 6 layers; middle two blocks run 3 times (layers "7-18" in 1-indexed wording). Looping middle 12 beat looping last 12 on 27/28 evals. Message gate initially blocks the message, gain grows during training. Every pass starts from the prelude output; passes 2-3 also read previous pass's message.
- "We use 4-bit NVFP4 precision in the expert layers on **all forward passes from pretraining through RL** ... The final 4 layers' forward passes ran in 8-bit (MXFP8)." "Deployed in the same numeric precision they were trained on—20 layers in NVFP4 and 4 in MXFP8—so there is no conversion loss."
- Pruning: started with 384 experts top-8; at one point in **midtraining** pruned to the 128 most-used per layer, then 1T tokens distilled from a larger internal model.
- "Inkling 2 Mini only supports a fixed number of looping passes"; varloop research model trained 1-5 passes (mostly 3), RL at 3.
- Instruct benchmark table (AA Index v5.0 20.1, Vals Index v2.2 46.5%, DeepSWE v1.1 48.2%, SWE-bench Verified 79.2%, GPQA etc. in the model card). This is the citeable table for GAP-SRC-01 (instruct only).

### 4.2 TM blog "Inkling 2 Mini Base" (Dec 11 2026) https://thinkingmachines.ai/news/inkling-2-mini-base/ [S]
- Base = checkpoint **at the end of healing** (post-pruning distillation), before SFT/midtraining-on-chat and RL. "Because of the extra step of pruning and distillation, the model's token probability distribution partly reflects that of the larger teacher".
- Same 26.4B looped MoE architecture; 3.4B active per pass, 5.4B across 3 passes.

### 4.3 HF model card thinkingmachines/Inkling-2-Mini-Base https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base (README raw) [S]
- "Trained with a context window of up to **512K** tokens." (Instruct is advertised as 1M by third parties: rustling README, cfc87 blog, 2611.29092.)
- **No benchmark suite for Base** ("We do not publish a standalone benchmark suite for Inkling 2 Mini Base").
- Supported: 1x DGX Spark; NVIDIA via SGLang, vLLM, Hugging Face; 32GB+ VRAM recommended. library_name: transformers.
- No safety post-training; text+image in, text out.

### 4.4 Raschka blog (Dec 11-12) https://sebastianraschka.com/blog/2026/inkling-2-mini-base-looped-transformer.html [S for his own measurement, unverified for us]
- DGX Spark, vLLM 0.35.0, varloop checkpoint, 4,096-token prompt, bs 1, 128 tokens: 1 pass 68.0 tok/s (14.7 ms), 2 passes 48.6 (20.6 ms), 3 passes 37.8 (26.4 ms): **~5.9 ms per extra pass**.

## 5. Community: engines and measurements on Apple silicon (closest to our target)

- **rustling** (Rust, Metal, Inkling-only) https://github.com/onatm/rustling README + docs/internals.md [unverified, read in full]
  - **Same machine class: "64 GB M4 Max with a 40-core GPU"**, Unsloth UD-Q4_K_M GGUF, greedy, copying off, 128 out tokens, median of 3:
    prompt time 30/2,413/15,194 tokens: rustling 0.5/12.3/73.9 s, llama.cpp 0.23/8.9/73.5 s; decode rustling 43.2/35.0/29.3 tok/s, llama.cpp 37.1/35.7/30.7 tok/s. [E] llama.cpp prefill ≈ 271 tok/s at 2.4K and ≈ 207 tok/s at 15K on M4 Max. These are the baselines ix-bench must beat; re-measure when the machine is quiet.
  - **Apple matrix product (MPS) returns NaN** "for half the outputs of products of some sizes, repeatably"; failures depend on more than shape; rustling checks every GPU product and redoes on CPU; one 10,291-token prompt came out wrong in its last 2,099 tokens before plain products were checked.
  - **Quantized activations are chaotic**: with activation fake-quant (as the model was trained), a last-bit difference flips 4-bit activation codes; over 48 visits hidden states drift ~25% apart while top-1 mostly agrees (22/25). Same prompt can differ depending on backend and on one-shot vs resumed-from-cache processing.
  - Metal objects leak without an autorelease pool on non-main threads (13 GB -> 5.1 GB after fix).
  - One-submission decode: ~1,900 kernels per token for 48 visits, replayed with only position changed. Batched verify costs 0.62x (short ctx) / 0.66x (15K ctx) a lone token per extra token (per-token scratch, weights re-read per token), so n-gram copying gained little on GPU.
  - n-gram "copying" (last 4 tokens match, propose up to 16): code-copy reply 483/567 copied tokens accepted (9.4 -> 14.8 tok/s, CPU path, instruct); agent turn log shows "3 of 21 proposed tokens accepted in 10 rounds". DSpark draft head (instruct mtp.safetensors) on CPU: code 8.7 -> 11.7 tok/s, prose 9.35 -> 9.5; draft confidence cutoff 0.8; drafter used only at 3 passes.
  - Snapshot cost: ~0.4 MB/token up to 1,024 tokens then 64 KB/token (rustling stores more than bf16 KV); trimming sliding layers' stale entries halved a snapshot.
  - Varloop on M1 Max: 1 pass 16.2, 2 passes 11.8, 3 passes 9.2, 4 passes 7.5 tok/s (CPU checkpoint path).
  - Reference implementations it cites: transformers ≥ 5.24.0 `models/inkling2` and `models/inkling2_loop`; llama.cpp `conversion/inkling2.py`; SGLang `test_inkling2_moe_kernels.py`; vLLM `models/inkling2/nvidia/ops` (activation quantisation).
- **Marathon Local (Subconscious)** https://www.subconscious.dev/local [unverified vendor claims]: M5 Max 36 GB, 32K-context decode with MTP: 47.7 tok/s vs llama.cpp 31.9; mlx-lm and vllm-metal could not load Inkling 2 Mini on launch day (2026-11-20).
- **exolabs via TM tweet** https://x.com/thinkymachines/status/2125691649888334056 [unverified]: 210 tok/s decode, 3,620 tok/s prefill on 96GB M5 Ultra; 125 / 1,750 on 48GB M5 Max.
- **megakernel-zoo** https://x.com/xingyudang/status/2124996440753623281 [unverified]: 123-194 tok/s on M5 Max with "exact speculative decoding with its own MTP head", one GPU kernel for the whole decode loop.
- **Niels Rogge** https://x.com/NielsRogge/status/2126407410973642911 [unverified]: mentions tuning mlx-serve on M4 Max prefill ~1300 -> ~1750 tok/s at 4-8K (from search excerpt; the tweet text fetched is about RTX PRO 6000 + DFlash2 264.5 tok/s).
- **MLX fused kernels on 24GB M4 Air** https://x.com/learntouseai/status/2124523901329760520 [unverified]: fused MessageGate + fused 1-token decode attention 22.5 -> 23.9 tok/s; 6-of-8 experts 26.5-30 tok/s "quality not fully evaluated" (do not copy).
- HN main thread (298 comments) https://news.ycombinator.com/item?id=50581260 [unverified user reports]: M1 Max 64GB ~18-20 tok/s (llama.cpp/unsloth 4-bit); "llama.cpp does not support nvfp4 on metal yet" (Nov 21); M5 MBP IQ4_NL runs; M1 Pro 32GB ~10 tok/s; 7900XTX llama.cpp ~26 tok/s initially, later ~53; "M1 Max can't saturate 400GB/s with the GPU" (one user claims 320-390 GB/s).
- HN lookatmyquant thread https://news.ycombinator.com/item?id=50591853: repo is MLX/Metal + CUDA trellis quant; claims "bit-exact 4-bit speculative decoding past 368 tok/s on an Apple M5 Max" [unverified].

## 6. Community: GPU engines (traps and numbers)

- **goethe.sh** https://www.goethe.sh/blog/inkling-2-mini-optimised-kernels [unverified]: RTX 5090, ~5.5 GB weights read per token in their layout -> 299 tok/s bandwidth cap; plain decode 212 tok/s (71%); verify attention 8 rows over 48 visits went 23.17 ms -> 1.01 ms by splitting KV and sizing grids to whole waves; FP8 KV; acceptance 2.4 tokens/round on chat T=0.7 vs 3.0-3.4 in SGLang/vLLM; round = 1.65x a plain step; "batch invariance, chunk invariance and seed-identical speculation are checked on the device for every build"; persistent kernel for ≤48 tokens because grouped prefill kernel padded 62/64 rows.
- **runtimenotes vLLM on GB10** https://runtimenotes.com/blog/getting-101-tok-s-from-inkling-2-mini-in-vllm-on-one-gb10/ [unverified]: routed experts 53% of a decode step, 44% of a 32K prefill; output head 926 MB (≈ 201024×2304×2 B, consistent with bf16 [E]); vLLM drafts greedily by default so its rejection sampler accepts fewer drafts than draft probabilities allow (+14-20% on sampled requests when fixed); per-prompt-length kernel recompiles caused median 2.3 s TTFT stalls (fixed by power-of-two bucketing, vLLM PR #69288 open); adaptive verify width +5%.
- **TandemEngine doc** https://github.com/TandemLLM/TandemEngine/blob/main/docs/inkling-2-mini.md [unverified]: 32 KiB/token global KV (8 global visits); +8 KiB/token per extra pass; none of the 1,244 tensors indexed by pass; DSpark and DFlash2 tap visits [5, 23, 41, 48]; changing num_passes disables drafters; load-time self-check proves multi-row verify == single-token decode across batch 1-96, chain and tree.
- **cfc87 "Serving below training precision"** https://cfc87.github.io/blog/end-to-end-nvfp4-inkling-2-mini/ [unverified]: layers 0-19 experts run **W4A4 NVFP4** (FP8 E4M3 per-16 scales, per-expert FP32 weight outer scale, **per-token activation outer scale**), citing TM's 4-bit training article; MXFP8 last 4 layers "for training stability"; naive PTQ of those to NVFP4 drops LiveCodeBench Pro 2.1 pts; QAD recovers.
- **X: SemiAnalysis / bjoern_pl / ahatamiz1 / henrylhtsang / 0xBakeer** (fxtwitter API reads):
  - https://x.com/bjoern_pl/status/2124468853094637742: per-pass KV is 32 KB/token vs 16 KB if shared; "SGLang has an option to do kv sharing but this is full sharing and might lead to degraded performance" [unverified opinion].
  - https://x.com/henrylhtsang/status/2131968694813421904 and quoted https://x.com/SonglinYang4/status/2128450454782874108: "terminal KV sharing" (pass 1 writes, overwritten by pass 2, 3) as a known varloop trick; cites arXiv 2502.05171, 2610.06833, 2610.31633 and vLLM PR #69028 (loop_share_cache) [not opened].
  - https://x.com/ahatamiz1/status/2124249919078977789: KV sharing across loops "no free lunch"; PLT shares loop-1 KV, Dory keeps final-loop KV [opinion].
  - https://x.com/0xBakeer/status/2127125908561547727: Inkling-2-Mini trained strictly at 3 passes; varloop table (SWE-bench Verified 1p 56.3% ... 3p 78.7%; GPQA 1p 69.6%, 2p 79.2%, 3p 84.2%) [quotes TM varloop card, not opened by me].
  - https://x.com/FT_IOxCS/status/2124623998151483619, https://x.com/fullctx/status/2125635607837688198, https://x.com/HeyLingerAI/status/2126890324131987802: DSpark/DFlash2 speedups on DGX Spark / M5 Ultra (instruct) [unverified].

## 7. What this means for GAP-SPD-* (summary)
- SPD-01 (n-gram/suffix on Base): no Base data anywhere. Priors: code-copy workloads high acceptance (rustling 483/567 on instruct; Illusion: n-gram wins on code editing), open-ended prose low (rustling agent turn 3/21; SuffixDecoding weak on Spec-Bench). Base continuation of long documents is plausibly n-gram-friendly [E]. Still open: measure.
- SPD-02 (instruct DSpark head on Base): head reads visits [5,23,41] + post-final-norm (48) [S local sentinel; taps unverified]; trained on instruct hidden states; Base is pre-SFT, so feature distribution shift is certain, magnitude unknown. DSpark mode also flips the SWA window convention in SGLang [S]. Open.
- SPD-03 (2-pass self-draft): Base trained only at 3 passes (TM blog). varloop 2-pass quality is close-ish to 3-pass on some evals but that is a different checkpoint. 2-pass on Base is out-of-distribution; acceptance unknown. Literature (2611.37142, LoopFold) needs trained predictors. Open.
- SPD-04 (expert union): MoE SD literature says union U is the dominant verify-cost predictor (R^2≈0.79 on a 128e/top-8 model) and static K can slow decode up to 1.5x; community Inkling numbers 8/52/112 for 1/8/32 tokens match independent-uniform routing exactly [E], so unproven. On Apple GPU, rustling measured 0.62-0.66x of a lone token per extra verified token with its per-token kernels [unverified]. Partial.

## 8. Could not read / limits
- Reddit: www.reddit.com and old.reddit.com JSON endpoints returned a block page; Context.dev search with site:reddit.com returned 0 results. No Reddit thread read.
- X: no search API; used Context.dev search (site:x.com) for discovery and api.fxtwitter.com for tweet text. Replies not read.
- Not opened: TM Connectionism 4-bit training article (link not present in fetched HTML), Tinker docs/cookbook, Goodfire GitHub/HF orgs, HF Spaces, mlx-lm PR #2086, unsloth #20, varloop model card, arXiv 2502.05171 / 2610.06833 / 2610.31633, vLLM PR #69028 / #69288, HF blog "inkling-2-mini-inference-hillclimb", oMLX PR #5512.
- FA4 / FP4-FA4 / LoopFold / LoopDuet / survey read at abstract + targeted-section depth, not end to end.
