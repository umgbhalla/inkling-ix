```text
id:         R-SRC-02
level:      L4
module:     docs/research
status:     partial
owner:      research-subagent
depends:    —
produces:   probes/results/SRC-02.md (notes per primary paper with links)
acceptance: Primary abstracts/key sections read for FA4, FP4 attention, looped-KV, spec-decode studies; notes linked
branch:     pk/R-SRC-02
```

# Findings (tags: [S] paper abstract/sections read [M] local check [E] interpretation)

- FlashAttention-4 (`arXiv:2603.05451`, MLSys 2026): Blackwell asymmetric scaling (tensor cores 2×, MUFU exp unchanged); ping-pong 2 Q tiles, TMEM accumulators, correction warpgroup, FMA+MUFU polynomial exp (10–25% emulated), conditional rescaling τ=log2(256)=8, 2-CTA backward, deterministic backward via semaphore; up to 1.3× cuDNN/2.7× Triton, ~1613 TFLOP/s BF16 B200. Our A1 chunk-partial left fold with sink is deliberately different (no running-max/conditional rescale in C-mode); no TMEM/TMA/2-CTA on M4; use ideas only for L4/fast-math or CUDA-anchor context [S].
- FP4 attention:
  - `arXiv:2609.04105` Hardware-Aware FP4 FA4 (2026-09-03): Direct-P maps scores to MXFP4 P, NVFP4 QK + MXFP4 PV; 2.13× BF16 fwd on GB200, but cosine ~0.94 vs BF16 and rel-L2 ~0.335; MXFP4 training diverges [S]. Too lossy/exact-unfit; no FP4 TC on M4.
  - `arXiv:2603.00040` Attn-QAT (2026-02-09): QAT needed; drop-in QAT unstable; B200 QK block-scaled ≤1.3× over BF16 FA4; quantizing PV slower on B200; B300 (2× exp) NVFP4 QK + FP8 PV 1.74× over FA4; RTX5090 1.5× over SageAttention3 [S]. Mixed QK4+PV8 is pragmatic, not full FP4.
  - `arXiv:2609.33135` MpFA (2026-09-27): QK4V8 NVFP4 QK + FP8 PV, fixed s_P=448, reverse KV order to delay sink, rank-one smoothing recovers 62.5% loss at ~2% overhead; prefill 1672–1817 TFLOPS 16K–128K (1.31× geomean BF16); at 4K 0.74–0.76× BF16; fully NVFP4 slower 0.87–0.90× [S]. Confirms full FP4 attention slower; only ≥8K crossover; do not chase on M4.
  - `arXiv:2505.11594` SageAttention3: 1038 TOPS RTX5090 FP4 attention; NVFP4 preferred over MXFP4 for accuracy; inference approximation [S].
  - `arXiv:2611.03344` FLAMIA: MXFP8/mixed NVFP4-FP8 training kernels, causal scale-leakage safeguards, packed-document local scaling, 1.10–1.42× fwd+bwd; training relevance only [S].
- Looped-KV:
  - `arXiv:2607.15456` Looped Latent Attention (LLA): loop-KV traces short low-rank trajectory; post-training codec; per-head LLA beats MLA/cross-layer sharing/KV quant/final-loop reuse; recurrent cache low-rank but not safely single-state; 21.3× compression at 4k on Ouro-1.4B; exact cache reduction; on-policy refinement 0.43→0.66 MATH-500 at 4× [S]. Supports X-SHARE lossy; learned codec needed.
  - `arXiv:2610.02383` Shared Memory in Looped Transformers (LPT): pretrain later recursions to read first recursion full cache + local window; 1.12–1.82 lower FineWeb-Edu PPL than same-size standard Transformer, 76–79% less context memory, 5 recursions; hybrid H-LPT [S]. Quality gain only when trained for sharing.
  - `arXiv:2510.24824` Parallel Loop Transformer (PLT): cross-loop parallelism + first-loop KV sharing + G-SWA w=64; sharing alone −50% KV/−19% latency but −3.4 pts accuracy (39.6→36.2), G-SWA restores 39.7 at 1.4% overhead [S].
  - `arXiv:2611.04137` LoopKV: per-(loop,layer) profile choose 4-bit/2-bit/reuse final-loop KV; later loops tolerate sharing better; skipping low-attention values compounds; Ouro-1.4B RTX PRO 6000 35% less KV than KIVI-4, 1.7–2.2× goodput, no significant average drops [S]. Template for X-SHARE/FAST policies.
  - `arXiv:2611.39694` TALA: token-derived base latent shared across all layers/recursions + stage latent; 12× KV compression, 28.4% fewer training FLOPs, 46.7% fewer FLOPs vs MLA at matched KV; pretraining method [S].
  - `arXiv:2610.07940` HLA: sliding window exact K/V + latent older; uptrain Ouro 1.4B/2.6B T=4; 10.7× cache shrink, 2.5×@1K / 7.4×@16K throughput; retains >97% accuracy (lossy) [S].
  - Also `2605.07721` MELT (single gated shared cache/layer, chunk-wise post-training/distillation), `2610.33360` LSTM-style shared KV with consistency loss (40.4% fewer params, cache sets 15→4, removes 81–89% continuation penalty) [S abstracts].
- Speculative decoding:
  - `2211.17192` Leviathan et al. (ICML 2023) and `2302.01318` Chen et al. (2023): rejection-sampling proofs/distribution-preserving speculative sampling; expected tokens (1−α^{γ+1})/(1−α) [S abstracts].
  - `2601.11580` SpecDecode performance/illusion (MLSys 2026): vLLM systematic study n-gram/EAGLE/EAGLE-3/draft/MTP; verification dominates; speedup falls with batch (Llama3.1-8B GSM8K EAGLE 1.73× B=1 → 1.21× B=128); measured vs upper bound gap [S].
  - `2607.17283` Lossless but Not Free (2026-07-19): M3-class 18GB; 5 Qwen2.5 configs; distribution equivalence χ² p=0.976 over ~9,209 tokens; greedy identical only on fp32 CPU (quantized Metal not batch-invariant, logit shift ~0.1); best 1.61× K=6 (mixed_3b 0.5B→3B MPS), 3/5 configs decelerate; llama.cpp Metal verify batch 2–7 serial per-position GEMV until batch 9–13; report draft/verify latency ratio + verify scaling curve; M-twins/verify must be batch-parallel [S].
  - `2610.34440` MoE spec decode expert bytes/bandwidth/best draft length (2026-10-25): dedup kernel faster only if ū(n)<r(n); r=0.32–0.75 on llama.cpp Metal/MLX/CUDA; dedup wins only 5–8 tokens/pass or never; per-slot kernel higher effective bandwidth; routing reuse ρ at n=9 0.76–0.86 vs uniform ≪; Lean-checked. Contradicts our spec/05 union-bytes-equal-bandwidth assumption; must measure per-slot vs dedup on M4; U(n) uniform is conservative; best k staircase [S].
  - `2610.38981` Why spec decoding works better than predicted on sparse MoE: 10 MoE 30B–1T; fine-grained models break concave speedup-batch; verify cost = activated-expert bytes + temporal overlap + GPU dynamics; L2 absorbs co-routed reads; IPF predicts unique experts <4% error [S].
  - `2411.04975` SuffixDecoding (NeurIPS 2025): n-gram/suffix tree drafter; agentic workloads AgenticSQL 5.3×, SWE-bench 2.5×; accepted 6.3/7.8 tokens; weak on non-agentic; hybrid with EAGLE-3 2.5×; workload-gate acceptance [S].
  - `2602.06036` DFlash: block diffusion parallel drafter, >6× lossless, up to 2.5× EAGLE-3; requires trained draft model [S].
  - "The 'Lossless' Illusion" (Hanyu Yang, alphaXiv/Zenodo 2026-10-16/24, preprint not peer-reviewed): 7 bugs (6 vLLM, 1 SGLang) found with lookup-table Llama oracles: SGLang NGRAM pads empty sibling slots with token 0 → emitted 0.538 vs 0.049 (~11×); vLLM V2 reuses uniforms after rejection (5/12 vs 1/2); vocab slicing/stride bugs; stop/budget processors miss uncommitted draft tokens; -1 padding accepted. Four implementation rules + lookup-table feasibility/CI test for our F-SPEC [S; preprint caveat].
- Status partial: notes complete for listed papers; deeper full reads still needed before CUDA-anchor/spec-decode/X-SHARE packets; add packet links then. Full notes/links in `probes/results/SRC-02.md`.
