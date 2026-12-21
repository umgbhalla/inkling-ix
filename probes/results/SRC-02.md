# GAP-SRC-02 — Primary papers: FlashAttention-4, FP4 attention, looped-KV, speculative decoding

Status: partial (notes complete for selected primary papers; deeper per-kernel/per-packet reads remain, especially before any CUDA-anchor or spec-decode packet)
Date: 2026-12-21
Method: fetched arXiv metadata (`https://export.arxiv.org/api/query?id_list=...`) and abstracts/HTML sections via arXiv/alphaXiv/web search. Tags: [S] primary paper abstract/section read; [M] local arithmetic/check; [E] estimate/our interpretation; [unverified] not read deeply.

Relevance key: our machine is M4 Max (no Blackwell FP4 tensor cores, no tensor memory, no neural accelerators); C-mode is bit-exact with fixed reduction trees and cannot adopt running-max/conditional-rescaling attention. Papers below inform (a) what NOT to copy into exact mode, (b) FAST/L4 options, (c) CUDA-anchor context, (d) spec-decode design and kill criteria.

---

## 1. FlashAttention-4

### arXiv 2603.05451 — "FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling" (2026-03-05; MLSys 2026)
- Authors/venue: Tri Dao et al. / Princeton+Colfax; MLSys 2026 proceedings [S].
- Links: https://arxiv.org/abs/2603.05451 · https://arxiv.org/html/2603.05451 · PDF https://arxiv.org/pdf/2603.05451 · MLSys https://mlsys.org/2026/papers/0c877a5e-b3eb-51cf-8893-ed41748ecc9d
- Abstract/key result [S]: targets Blackwell (B200/GB200). Asymmetric scaling: tensor cores double throughput vs Hopper but MUFU.EX2 (exp) throughput does not; attention shifts to jointly softmax+GEMM bound. FA4 achieves up to 1.3× over cuDNN 9.13 and 2.7× over Triton on B200 BF16, reaching ~1613 TFLOP/s (71% utilization).
- Mechanism [S from HTML]:
  - Two query tiles per CTA (ping-pong Q tiles, 128 tokens each), two softmax warpgroups + one correction warpgroup + one TMA/tensor-core warpgroup; accumulators in Blackwell tensor memory (TMEM), P transferred via TMEM, decoupled output rescaling.
  - Tile analysis: for M=N=d=128: MMA compute 1024 cycles, shared memory 768, exponential 1024; for M=256,N=d=128: MMA 2048, shared memory 1536, exp 2048 — MMA+exp bottleneck.
  - Software emulation of 2^x: Cody–Waite range reduction + Sollya polynomial via FMA units, split across MUFU and FMA units; only 10–25% of entries use emulation to limit registers.
  - Conditional rescaling: keep running max unless new max exceeds old by τ (typical τ = log2(256) = 8.0), skipping rescale of O; final normalisation by true final max/sum.
  - Backward: 2-CTA MMA with DSMEM exchange to halve shared-memory traffic; deterministic backward mode via semaphore lock over dQ global reductions (nondeterministic by default due to atomics); SPT ordering for causal.
  - Entirely in CuTe-DSL embedded in Python; 20–30× faster compile than C++ templates.
- Relevance to inkling-ix:
  - Our A1 canonical attention is an **absolute-index-aligned 256-key chunk-partial left fold with sink partial**, not FA4's running-max/conditional rescaling. FA4's conditional rescaling changes rounding (and its exp emulation/polynomial differs from hardware MUFU) → cannot be used in C-mode; treat as an L4/FAST idea at most.
  - Its polynomial-exp split (MUFU+FMA) is a useful idea for fast-math L4 kernels, but our D1/cspec polynomial already fixes coefficients for bit-exact CPU/GPU parity; do not mix.
  - Hardware features (TMEM, TMA, 2-CTA clusters, warpgroup specialisation) do not exist on M4 in the same form; M4 simdgroup matrix is 8×8, no tensor memory; our planner uses 256-key chunks for algebraic canonicality, not FA4's tiling.
  - Deterministic backward via lock illustrates cost of deterministic reductions (not needed v1 inference).
  - Source for spec/05/06 design rationale and CUDA-anchor comparison only. No kernel port expected.

---

## 2. FP4 / low-bit attention

### arXiv 2609.04105 — "Hardware-Aware FP4 FlashAttention-4" (2026-09-03)
- Links: https://arxiv.org/abs/2609.04105 · HTML https://arxiv.org/html/2609.04105
- Key points [S]:
  - Blackwell FP4 tensor cores do not automatically speed up attention because softmax conversion and on-chip dependencies dominate once matrix products shrink.
  - **Direct-P** (noncausal inference): maps normalized scores directly to MXFP4 probability codes; normalizes the same rounded values consumed by PV; Q,K use NVFP4 with adjacent K64 scales folded offline (MSE rule); P,V use MXFP4 with E8M0 scale per N32 probability block; selects hardware exponentials selectively.
  - Reports up to 2.13× BF16 forward throughput on GB200; D128/H64/S8192 ~2900–3116 TFLOP/s (GB200/B300).
  - Accuracy is dramatically lower than BF16: Table 7 cosine ~0.943–0.951 vs BF16, relative-L2 ~0.335 on D128 shapes; HAO NV/FP8 has cosine 0.9899. "Every tested MXFP4 probability/value training trajectory diverges"; causal training path keeps FP8 probabilities/values.
  - "Full FP4" refers only to Q/K/P/V attention operands, not whole transformer.
- Relevance:
  - FP4 attention is an **L4/L5 trade** with large error (cos ~0.94 in their forward route), unsuitable for exact mode and likely too lossy for our FAST gate (KL<5e-3, top-1≥98.5%) without major training/compensation. M4 has no FP4 tensor cores; only relevant to CUDA anchor (B200/B300) or if FAST onto other hardware. Also confirms attention softmax/exp/quantization overhead dominates; keeps our plan to use bf16/fp16 simdgroup for exact attention and avoid FP4 attention on M4.

### arXiv 2603.00040 — "Attn-QAT: 4-Bit Attention With Quantization-Aware Training" (2026-02-09; HTML updated 2026-08)
- Links: https://arxiv.org/abs/2603.00040 · https://arxiv.org/html/2603.00040
- Key points [S]:
  - First systematic study of 4-bit QAT for attention; naive "drop-in QAT" (FP4 forward + high-precision FA backward) is unstable; two principles: match low-precision recomputation of attention scores in backward, and resolve implicit precision assumptions in FA gradient.
  - Fused Triton kernels; B200/B300 inference extends FA4 with NVFP4/MXFP8 QK and FP8/BF16 PV.
  - B200: block-scaled NVFP4 QK yields at most **1.3× over BF16 FA4**; quantizing PV additionally is **slower** than BF16 forward (online P quantization lengthens softmax critical path). B300 doubles exp throughput → NVFP4 QK + FP8 PV reaches 2677 TFLOPS (~1.74× BF16 FA4) and up to 1.74× over FA4 on GB300; RTX 5090 up to 1.5× over SageAttention3.
  - Mixed precision is the pragmatic regime: NVFP4/MXFP8 QK + FP8 PV; not full FP4.
- Relevance: For our FAST/attention, FP4 P/V is not attractive even on Blackwell hardware; softmax/exp is the bottleneck. For our M4 there are no such tensor cores; for CUDA anchor we only care about SGLang reference (FA4 BF16), not FP4 attention.

### arXiv 2609.33135 — "MpFA: Hardware-Efficient Train-Free QK4V8 FlashAttention Kernels on Blackwell GPUs" (2026-09-27; v2 2026-11-10)
- Links: https://arxiv.org/abs/2609.33135 · https://arxiv.org/html/2609.33135
- Key points [S]:
  - Mixed precision QK4PV8: NVFP4 Q and K (one E4M3 scale per 16 head-dim elements), FP8 P and V; softmax states m,l and PV accumulator FP32; output BF16.
  - Fixed analytic scale s_P=448 for P (since P≤1 after max subtraction), avoids per-block dynamic amax; reverse KV-block traversal delays attention-sink block that pushes probabilities into E4M3 subnormal range (online softmax is traversal-order invariant; reversal changes only finite-precision rounding).
  - Rank-one smoothing compensation implemented as extra Tensor Core MMA recovers 62.5% of accuracy loss at ~2% kernel overhead.
  - Prefill: 1672–1817 TFLOPS at 16K–128K, 1.31× geometric-mean over BF16 FA4; direct NVFP4+FP8 1.35×; FP8 FlashInfer 1.12×; at 4K only 0.74–0.76× of BF16; fully NVFP4 slowest 0.87–0.90× BF16 at long seq due to PV overhead.
  - Rank-one compensation recovers 62.5% of accuracy loss; not tested on our exact gate; relative accuracy remains approximate.
- Relevance: Strong evidence that **fully FP4 attention (including P/V) is slower** than mixed QK4+PV8 on Blackwell, and crossover is ~8K tokens; at short/medium context attention gains can be negative. Supports keeping our exact attention bf16 and not chasing FP4 attention; for CUDA anchor, SGLang FA4 uses BF16 attention, so anchor does not need FP4 attention. Fixed-scale P and sink-order observations connect to our A1 sink-seeded left fold (we handle sink exactly by partial seed; no need for reverse traversal).

### arXiv 2505.11594 — "SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training" (2025-05-16; v3)
- Links: https://arxiv.org/abs/2505.11594
- Key points [S abstract/HTML excerpt]:
  - Uses Blackwell FP4 Tensor Cores for attention; reports 1038 TOPS on RTX 5090 (~5× over fastest FlashAttention FP16) for FP4 attention; applies microscaling to both QK and PV.
  - Chooses **NVFP4** over MXFP4 because NVFP4 accuracy is much higher for attention quantization (block 16 + E4M3 scale vs block 32 + E8M0); smooths Q/K as in SageAttention2.
  - Quantization formula s=max/6, code=round(x/s) (E2M1); both QK^T and softmax(QK^T)V FP4 ≥ inference trade-off.
- Relevance: illustrates NVFP4 vs MXFP4 accuracy trade and that SageAttention3 is inference-oriented / approximate; M4 no FP4 TC; only context for L4 KV/attention quantization experiments (e.g. if we ever try FP4 KV, NVFP4 would be preferred format, but our checkpoint already uses NVFP4 weights and bf16 KV; FAST X-KV8 is FP8 KV).

### arXiv 2611.03344 — "FLAMIA: FLAsh MIcroscaling Attention for Fast and Causally Safe Training on Blackwell" (2026-11-02)
- Links: https://arxiv.org/abs/2611.03344 · HTML https://arxiv.org/html/2611.03344v1
- Key points [S abstract]: family of Blackwell attention kernels for MXFP8 and mixed NVFP4/FP8 training; token-block scaling reusing quantized operands across orientations; safeguards against scale-induced causal leakage; consistent forward/backward numerics; document-local scaling for packed variable-length documents without repacking; MXFP8 path accelerates combined fwd+bwd incl. quantization by 1.10–1.40× B200 and 1.06–1.42× B300 vs fastest evaluated baseline; training stability/quality on pretraining Llama-style models.
- Relevance: mostly training (we do inference only v1); the causal-leakage safeguard is a warning if we ever pack documents into one prefill chunk with block-scaled low precision (our exact mode uses bf16/FP8 weights, fixed trees and per-sequence masking; tokenizer/BOS boundaries must be exact, not shared scales). Note for future L4 prefill quantization.

---

## 3. Looped-KV / cross-loop KV sharing papers

Context: Inkling 2 Mini Base has 24 layers, layers 6–17 looped 3 times; per-pass KV (48 visits, 40 local rings + 8 global caches at T=3) is what Base was trained with (refmath §5, spec/01). X-SHARE and X-PASS are L4 lossy features; these papers show how others exploit loop-KV structure but almost all need training/uptraining or a lossy codec.

### arXiv 2607.15456 — "Looped Latent Attention: Cross-Loop KV Compression for Looped Transformers" (2026-07-16; v2)
- Links: https://arxiv.org/abs/2607.15456
- Key points [S]:
  - Per token, layer, head, K/V vectors across loops trace a **short low-rank trajectory**; head and layer axes flatter.
  - Looped Latent Attention (LLA): post-training cache codec storing compact K/V latents per (layer, head, axis); reconstruct loop-specific K/V on read; per-head codec compresses recurrence; LLA-2D also folds heads into one latent for extreme compression. Codec initialized from SVD of teacher activations, refined with logit/attention-output distillation.
  - At matched cache budget, per-head LLA outperforms head-axis MLA, cross-layer sharing, KV quantization and final-loop reuse; recurrent cache is low-rank but **not safely collapsible to a single state**.
  - Same axis advantage on Ouro-2.6B-Thinking, transfers to Huginn-3.5B (SVD codec near-lossless to 32× in decoder-independent eval); exact cache reduction (latents); 21.3× compression increases Ouro-1.4B batch capacity at 4k from 32 to 768 sequences on one H200.
  - On-policy refinement for long reasoning rollouts raises MATH-500 accuracy at 4× from 0.43 to 0.66.
- Relevance: Direct evidence against exact cross-pass KV sharing without a learned codec; supports X-SHARE as lossy. Potential FAST experiment: learn low-rank loop-KV codec for Base (requires calibration/distillation, outside M4 exact scope; could be M12/E7/E11 research). For GAP-SPD/FAST, if implementing X-SHARE use this as baseline comparator.

### arXiv 2610.02383 — "The Surprising Effectiveness of Shared Memory in Looped Transformers" (2026-10-01)
- Links: https://arxiv.org/abs/2610.02383
- Key points [S]:
  - Pretrains looped LMs (LPT) to share memory: only first recursion writes full-context KV cache; later recursions read shared cache plus a short local window of their own KV (single softmax over union; ω = T gives full cache + shared).
  - Hybrid variant (H-LPT) with linear attention layers: each later recursion keeps own recurrent state; full-attention layers apply shared memory.
  - 150M–1B params, 5 recursions: hybrid lowers FineWeb-Edu validation perplexity by 1.12–1.82 vs same-size standard Transformer using 76–79% less context memory; shared and local memory develop different representations; later recursions attend mostly to shared memory; shared memory acts as gradient highway to first recursion.
- Relevance: Shows sharing can even improve quality **when trained that way**; Base was not trained with sharing, so adding sharing post hoc is L4 and likely degrades. Supports our X-SHARE being reported separately and never assumed exact. Also motivates training-time extensions (out of scope).

### arXiv 2510.24824 — "Parallel Loop Transformer for Efficient Test-Time Computation Scaling" (2025-10-28)
- Links: https://arxiv.org/abs/2510.24824
- Key points [S]:
  - PLT: Cross-Loop Parallelism (different loops for different tokens concurrently in single pass) + Efficient Representation Enhancement: first-loop KV cache shared with all later loops, plus gated sliding-window attention (G-SWA, window w=64) for later loops; head-wise sigmoid gate fuses local SWA and global attention on shared KV.
  - Example results (their small model): KV sharing cuts KV memory 560M→280M (−50%) and latency 5.9→4.8 ms (−19%), but lowers average accuracy benefit by 3.4 points (39.6→36.2); adding G-SWA restores to 39.7 (+3.5) at 1.4% KV overhead and ~no latency penalty.
  - Requires architecture/training changes; not drop-in for existing Base.
- Relevance: Another example that first-loop sharing alone costs accuracy unless paired with local window/gating and training; supports X-SHARE lossiness and suggests a possible FAST policy (share global KV + keep local rings) as a research knob, not exact.

### arXiv 2611.04137 — "LoopKV: Loop-Aware KV Cache Compression for Serving Looped Transformers" (2026-11-03)
- Links: https://arxiv.org/abs/2611.04137
- Key points [S]:
  - Ouro looped models keep separate KV per loop; sensitivity varies by (loop, layer) cell; uniform-bit quantization/fixed rules suboptimal; later loops generally tolerate sharing better; skipping low-attention values compounds errors across loops.
  - LoopKV: one-time offline profile selects 4-bit storage, 2-bit storage, or reuse of final loop's KV per cell; planner minimizes reads under damage/storage budgets; decoder reads high 2 bits of each 4-bit value and fetches low bits only where attention requires 4-bit precision; fused kernel in vLLM.
  - Ouro-1.4B on RTX PRO 6000: LoopKV-M stores 35% less KV than uniform 4-bit KIVI-4 on same fused kernel+CUDA graph; sustains 1.7–2.2× KIVI-4 goodput under latency SLO at 16K max length; no average on six public benchmarks significantly below BF16.
- Relevance: Strong template for X-SHARE / FAST KV policies: per-(layer,loop) cell decisions from offline profile, not uniform; "later loops tolerate sharing better" matches GF's block-3 self-read pattern and may inform where sharing is safe; requires calibration on Base and is L4 lossy. Could feed E7/E11 and GAP-SPD/FAST search.

### arXiv 2611.39694 — "Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents" (TALA; 2026-11-29; v2)
- Links: https://arxiv.org/abs/2611.39694
- Key points [S]:
  - Learns cross-recursion KV reuse during pretraining; later recursions favor early histories while retaining intermediate ones; propose Token-Anchored Latent Attention (TALA): one token-derived base latent shared across all layers and recursions, plus compact stage-specific latent; per-layer projections of base+stage summed to form K/V.
  - 12× KV compression; ~28.4% fewer training FLOPs in equal-token pretraining; lower validation NLL and higher commonsense/RULER-NIAH; 100B-token pretraining of 1.2B models: reaches same training loss with 46.7% fewer FLOPs than looped Transformer with MLA at matched KV budgets; advantages grow under tighter KV budgets; extends to conventional Transformers.
- Relevance: Pretraining-time method, not drop-in on Base; reinforces that cross-loop/layer KV sharing needs learned base+stage structure; supports lossy-only classification of X-SHARE; useful for future training research.

### arXiv 2610.07940 — "Hybrid Latent Attention for Looped Language Models" (HLA; 2026-10-06)
- Links: https://arxiv.org/abs/2610.07940 · HTML https://arxiv.org/html/2610.07940
- Key points [S]: Keeps exact K/V within sliding window W; older tokens stored as compact latent that each loop's query reads directly without reconstructing K/V; uptrained on Ouro looped models (T=4, 1.4B/2.6B) with pretrained weights frozen, training only added parameters to reproduce original attention; cache shrinks 10.7×; fits 4.0–8.8× more concurrent sequences; decoding throughput +2.5× at 1K and up to 7.4× at 16K; retains >97% accuracy on math/knowledge/reasoning and 96–100% long-context retrieval to 16K.
- Relevance: A lossy uptraining approach for looped KV; note ~3% accuracy loss even with uptraining; not exact; potential L4 FAST research direction (latent KV) but Base lacks trained adapters.

### Other looped-KV papers found (brief; not all read deeply)
- arXiv 2605.07721 — "Memory-Efficient Looped Transformer: Decoupling Compute from Memory in Looped Language Models" (MELT, 2026-05-08; v3) [S abstract]: one KV cache per layer shared across loops, updated by learnable gating; two-phase chunk-wise training (interpolated transition + attention-aligned distillation from LoopLM/Ouro); fine-tuned from Ouro outperforms comparable standard LLMs with constant memory; post-training procedure.
- arXiv 2610.33360 — "LSTM-Style Looped Transformers with Shared KV Caches" (2026-10-23) [S abstract]: single KV cache across recurrent core, 40.4% fewer params than untied control at matched forward FLOPs, persistent cache sets 15→4; parallel training supplies cache entries from standard-attention pass, continuation uses recursive shared attention; consistency loss over final 10% training removes 81–89% of continuation-loss penalty; widths 1024..?, FineWeb, 1.05–4.19B tokens; tying cost smallest at low token budgets.
- Relevance for all: loop-KV sharing is an active design axis; every no-codec variant needs training/uptraining; do not treat per-pass KV as wasted on Base. Our Base must keep 48-visit per-pass KV for exact mode; X-SHARE/X-PASS are L4 research.

---

## 4. Speculative decoding

### Foundational sampling proofs
- **arXiv 2211.17192** — Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding" (ICML 2023; v2) [S abstract]. Links: https://arxiv.org/abs/2211.17192. Introduces speculative decoding; draft model proposes γ tokens, target scores in parallel; acceptance/rejection sampling preserves target distribution exactly; expected tokens per step (1−α^{γ+1})/(1−α); proves speedup under latency assumptions. Our spec/04 "L2 speculative decoding" / plan §7.6 relies on this rejection-sampling argument.
- **arXiv 2302.01318** — Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling" (DeepMind, 2023) [S abstract]. Links: https://arxiv.org/abs/2302.01318. Independently introduces speculative sampling with modified rejection sampling preserving target distribution; parallel scoring of short continuations from a faster draft; reported ~2–2.5× speedup on 70B Chinchilla (abstract-level; not re-read). Our spec-decode verify/sample loop can cite both; implementation details (fresh uniforms, residual normalization) per "Lossless Illusion" below.

### System/empirical studies
- **arXiv 2601.11580** — "Speculative Decoding: Performance or Illusion?" (MLSys 2026; arXiv 2026-01-01, v2 2026-03-18) [S abstract/HTML]. Links: https://arxiv.org/abs/2601.11580 · https://arxiv.org/html/2601.11580 · MLSys https://proceedings.mlsys.org/paper_files/paper/2026/hash/554e056fe2b6d9fd27ffcd3367ae1267-Abstract-Conference.html · code https://github.com/orgs/SpecDecode-Bench/repositories.
  - First systematic study on production vLLM; variants n-gram, EAGLE/EAGLE-3, draft-model, multi-token prediction; diverse workloads/models/batch sizes.
  - Findings [S]: verification by target dominates execution; acceptance length varies markedly across output positions, requests, datasets; measured performance vs theoretical upper bound reveals substantial gap; larger batch improves absolute throughput but reduces relative speedup (e.g. Llama3.1-8B GSM8K EAGLE speedup drops 1.73× at B=1 to 1.21× at B=128).
  - Relevance: Our B≤8 decode; spec decode attractive mainly at low batch/long context/latency-bound; verify cost model must include target pass; avoid extrapolating single-stream speedups to batch>1; plan's no spec at B>2 (plan §7.3) matches.
- **arXiv 2607.17283** — "Lossless but Not Free: An Empirical Anatomy of Speculative Decoding on Consumer Hardware" (2026-07-19; Param Chordiya) [S full HTML/abstract sections].
  - Links: https://arxiv.org/abs/2607.17283 · https://www.alphaxiv.org/abs/2607.17283
  - Setup: Apple-silicon M3-class laptop 18 GB, macOS 26.5, PyTorch MPS/CPU/llama.cpp-Metal; Qwen2.5 draft/target pairs; five configs; K-sweeps.
  - Distribution equivalence: 100 prompts ×100 tokens T=1, ~9,209 spec vs 9,214 baseline tokens; binned χ²=162.5, dof=200, p=0.976; greedy identical on 5/5 prompts **only on fp32-CPU**; quantized Metal logits not batch-invariant (logit shifts ~0.1 between batch-of-5 and single, flipping near-ties). Important for us: batch invariance (R2/P18) is a backend property prerequisite for bit-exact greedy compare; our fixed-tree M-twins target that.
  - Results: best config mixed_3b (0.5B q8_0 draft → 3B fp16 MPS target): 1.57× at K=4 (43.3% pooled acceptance), 1.61× at K=6; mixed 1.40×; three llama.cpp-Metal verifier configs decelerate (0.50×, 0.52×, 0.33×). Acceptance declines by position: primary 75.4/57.7/44.7/35.9%; mixed_3b 66.4/48.0/34.8/24.2%; K-sweep acceptance 69.7% (K=1) →37.8% (K=6) →22.8% (K=12).
  - Mechanism of failure: llama.cpp Metal verify batch 2–7 executes per-position quantized GEMV (serial) until batch ~9–13 switches to matrix-matrix kernel; verify cost grows ~linearly (7B q4: 51.0 ms for 2 tokens, 74.7 for 3, 164.9 for 5, 218.5 for 7, flat 141 ms at 9–13). MPS verifier batch ratio 1.20× (42.3 vs 35.2 ms for 5 vs 1 token) and is genuinely parallel.
  - Conclusion: spec decode pays only when verification is genuinely batch-parallel and draft/target latency gap is real; recommend reporting draft-step/target-step ratio and verify-batch scaling curve. Sampling overhead <1 ms (~2.2%).
  - Relevance: Directly supports our plan's M11 kill (<1.15×), M-twins up to 8, and warning that M=2..8 verify kernels must not fall back to serial per-slot GEMV; must measure verify scaling on M4 and verify batch-invariance. Our C-mode exact batch invariance makes greedy spec-on==spec-off testable; quantized Metal-style deceleration is the failure mode to avoid.
- **arXiv 2610.34440** — "Speculative Decoding for Mixture-of-Experts Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length" (2026-10-25; Yuzheng Lan et al.) [S full HTML]. Links: https://arxiv.org/abs/2610.34440 · HTML https://arxiv.org/html/2610.34440v1.
  - Model: per layer, router selects m experts; pass of n tokens needs union size X_l,t(n), mean U_l(n); reuse ρ_l(n); under independent uniform routing 1−ρ_l(n)=q^{n−1}, q=1−m/N (matches our U(n)=128(1−(120/128)^n) if m=8,N=128 and stationary independent across tokens; actual traces have higher reuse: layer mean ρ_l(2)=0.363/0.480/0.492 for OLMoE/Qwen3/gpt-oss; at n=9 mean 0.762/0.780/0.856 — far above uniform, so our U(n) formula is conservative upper bound).
  - Two kernels: per-slot (each token×expert separately, reads repeated experts per slot) vs deduplicating (each distinct expert once per pass). Requests: per-slot mnW; dedup E_dedup(n)=Σ w_l U_l(n).
  - **Key result**: deduplicating kernel is faster iff share of per-slot bytes ū(n) < effective-bandwidth ratio r(n)=β_dedup/β_slot. Measured on llama.cpp Metal, MLX-LM and llama.cpp CUDA (modified to dedup): r(n)=0.32–0.75; per-slot kernel generally has **higher effective bandwidth** (repeated reads hit caches / dedup kernel less efficient); at n=2 ū=0.72–0.83 > r everywhere → dedup slower at 2 tokens; dedup faster only from 5–8 tokens/pass or never depending on model/engine. On llama.cpp Metal r=0.37–0.75; re-read cost c_re/c_u 0.88–1.04 (caching doesn't explain gap on Metal; dedup kernel itself moves 65–147 GB/s at n=2 vs slot 131–250 GB/s).
  - Best draft length k* is monotone staircase in acceptance a; speedup condition V(k)−V(0) < (a+…+a^k)V(0); Lean-checked main steps; fit bandwidth per layer in under an hour; predictions within one pass size in 10/12 configs; predictions match measured savings on CUDA/MLX all points and 36/48 Metal points.
  - Relevance: **Critical for spec/05 cost model**: line "t_verify(k) includes union-of-experts bytes: E[|∪ experts over k+1 tokens|] × 4.48 MB per layer visit" assumes deduplicating kernel with equal bandwidth. This paper says that is wrong for k+1 ≤ ~8 on llama.cpp Metal/MLX: per-slot kernel can be faster despite reading more bytes because dedup runs at lower effective bandwidth; need measure both kernels on M4 for our MoE shapes (M=1..8) and include r(n), ū(n) in cost model. Also affects GAP-SPD-04: measure expert union and both kernel bandwidths; draft length optimum may differ; our greedy expert union formula is conservative for routing overlap but per-slot bytes matter.
- **arXiv 2610.38981** — "Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models" (2026-10-xx) [S abstract]. Links: https://arxiv.org/abs/2610.38981.
  - Evaluates 10 sparse MoE models (30B–1T params, 8–512 experts): recent fine-grained models show higher speedup at low batch size, breaking prior concave speedup-vs-batch predictions based on expert saturation.
  - Verification cost governed not only by activated-expert bytes but also temporal overlap across draft tokens and GPU execution dynamics; at low batch, MoE layers in fine-grained models are smaller share of runtime than of weights; on H100 profiling attributes this to higher bandwidth utilization of MoE kernels vs attention, and L2 absorbing repeated reads of co-routed experts; routing overlap across draft tokens further reduces unique experts vs independence assumptions.
  - Max-entropy Iterative Proportional Fitting (IPF) predicts unique expert counts from routing-overlap statistics with <4% error; narrows gap to real-model curves.
  - Relevance: Our U(n) independence formula overestimates union; need empirical U_emp (GAP-SPD-04/P14) and account for L2/caching and kernel efficiency; spec/05 cost model should be fit after measuring; supports measuring on M4 rather than extrapolating.
- **arXiv 2602.06036** — "DFlash: Block Diffusion for Flash Speculative Decoding" (2026-02-xx; v2) [S abstract]. Links: https://arxiv.org/abs/2602.06036. Lightweight block diffusion model for parallel draft generation (single forward pass), conditioned on target context features; claims >6× lossless acceleration across models/tasks, up to 2.5× higher speedup than EAGLE-3. Relevance: drafter-head architecture option for F-DRAFT-HEAD/future; distribution exactness still relies on target rejection sampling; requires training a draft model; not in v1.
- **arXiv 2411.04975** — "SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications" (NeurIPS 2025; v3) [S abstract]. Links: https://arxiv.org/abs/2411.04975. Suffix-tree/n-gram drafter with adaptive speculation; targets repetitive agentic workloads; AgenticSQL 5.3× vs vanilla, 2.8× over EAGLE-2/3; SWE-Bench 2.5× vs vanilla, 1.7× over PLD; mean accepted tokens 6.3 (AgenticSQL), 7.8 (SWE-Bench); weaker on non-agentic Spec-Bench (EAGLE-2/3/Token Recycling beat standalone); hybrid with EAGLE-3 gets best of both. Relevance: F-DRAFT-NGRAM / GAP-SPD-01: suffix drafting likely shines on repetitive code/docs/agent transcripts, not generic FineWeb prose; spec-decode should be workload-gated (plan says only when P_match·E(k)>r(k+1)−1); acceptance must be measured per workload.
- **"The 'Lossless' Illusion: How Speculative Decoding Silently Changes What LLMs Say"** — Hanyu Yang, alphaXiv / Zenodo DOI 10.5281/zenodo.23621028, published 2026-10-16/24; not peer-reviewed preprint, solo author [S alphaXiv/abstract + sections]. Links: https://www.alphaxiv.org/abs/2610.speculative-decoding-distribution-shifts · https://www.alphaxiv.org/abs/2610.speculative-decoding-distribution-shifts.pdf · DOI https://doi.org/10.5281/zenodo.23621028.
  - Uses lookup-table Llama-format models inside vLLM/SGLang with exact target distributions; finds 7 bugs (6 vLLM, 1 SGLang) where speculative decoding shifts output distribution while server runs normally. Four required checks mirror Leviathan: (1) resample rejected token from adjusted residual; (2) logit processors/stop/min_tokens/grammar/thinking budgets must see uncommitted draft tokens; (3) verifier gets exact draft distribution with same vocab width/row stride, no padding real token IDs; (4) fresh uniform per acceptance check.
  - Specifics: SGLang NGRAM pads unused sibling slots with token 0 ('!'); verifier tries siblings → token 0 emitted 0.538 vs true 0.049 (~11×); setting speculative_num_draft_tokens=2 fixes. vLLM V2 block verifier reuses uniforms after rejection → third-position 'a' prob 5/12 vs 1/2. vLLM V1 min_tokens/thinking budgets only see committed tokens → duplicate `</think>`/overlong outputs. vLLM vocab-slicing when draft head has smaller vocab (token never emitted; TV 0.59); narrow draft_probs read at wider stride → stray ids/GPU fault; CPU fallback accepts -1 padding.
  - Relevance: Direct warning for F-SPEC/C-HOOK; our spec/04/L2 proof is math, implementation must add known-answer feasibility tests (small lookup/logit-table oracle in CI), never pad draft slots with token 0, pass uncommitted tokens to stop/grammar processors, fresh uniforms per position, same vocab width/stride. Plan §7.6 already cites "Lossless Illusion" for never padding unfilled slots and fresh uniform per position; this report records exact findings and tests to adopt. Note this is a preprint (not peer-reviewed) [S caveat].

### Spec-decode summary for our packets
- Keep exact distribution proof (Leviathan/Chen); implement four checks above; add C-mode batch-invariance test before any greedy spec parity claim.
- Verify cost model must include: per-slot vs dedup MoE kernel bandwidths r(n), real union U_emp(n), draft step cost h(k), host overhead; do not assume union-bytes model.
- Our M4 M-twins M=2..8 must be measured for verify scaling; if verify is serial per slot (as quantized Metal was below batch 9–13), spec decode loses. Measure before M11.
- Suffix/n-gram drafting best on repetitive workloads; workload-gate and measure acceptance α per workload; greedy spec-on==spec-off CI via R2 only if batch invariant.

---

## 5. Primary-read status / to do before specific packets
- Read fully before CUDA-anchor refresh: rerun FA4/SGLang attention background not needed; anchor uses SGLang default FA4 BF16; note our A1 differs by design.
- Before any FP4 attention experiment: read Attn-QAT/MpFA/FA4 fully; but current conclusion is do not use FP4 attention on M4 (no HW) and not in exact mode; L4 gate likely rejects (cos ~0.94 papers).
- Before X-SHARE/E7: read LLA (2607.15456), LoopKV (2611.04137), LPT (2610.02383), PLT (2510.24824) in full; all confirm sharing is lossy/needs training; use per-(layer,loop) sensitivity methods.
- Before M11/F-SPEC/GAP-SPD-04: read 2610.34440 and 2610.38981 fully; implement benchmark of per-slot vs dedup MoE kernels on M4; add lookup-table spec-decode oracle test inspired by Lossless Illusion.

Source fetch:
```bash
curl -s 'https://export.arxiv.org/api/query?id_list=2603.05451,2609.04105,2603.00040,2609.33135,2505.11594,2611.03344,2607.15456,2610.02383,2510.24824,2611.04137,2611.39694,2610.07940,2605.07721,2610.33360,2211.17192,2302.01318,2601.11580,2607.17283,2610.34440,2610.38981,2602.06036,2411.04975'
```
