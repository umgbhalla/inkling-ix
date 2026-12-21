# HF discussions: Inkling-2-Mini-Base, Inkling-2-Mini, Inkling-2-Small, ggml-org GGUF, unsloth GGUF

Collected 2026-12-21 via the HF API (`/api/models/<id>/discussions?p=N` then `/api/models/<id>/discussions/<n>` for every thread; raw JSON in
`/private/tmp/claude-501/s/418748911588/scratchpad/hfdisc/`). 189 threads, 0 fetch failures, ~613K characters of comment text.
Counts: Base 3, Inkling-2-Mini 108 (#58 absent from API listing), Inkling-2-Small 22, ggml-org GGUF 10, unsloth GGUF 46 (numbers #25, #39-46 absent from the listing: deleted or hidden; not readable).

Tags: **[M]** measured here, **[S]** primary source read (URL or file:line), **[E]** estimate, **[unverified]** claim by a poster, not checked by me.
Ladder levels (spec/00-principles.md): L0 exact-R, L1 bit-exact, L2 distribution-exact, L3 bounded, L4 measured/lossy.
"Verified" below means I checked the claim against SGLang source at ffc106df (local copies in `scratchpad/sgl/` and `scratchpad/hfdisc-src/`) or against the Base repo's own config files (fetched to `scratchpad/hfdisc-src/base-cfg/`, Base repo sha b733a3f3).

Local cross-check sources used:
- SG-M = scratchpad/sgl/inkling2.py (SGLang srt model, ffc106df)
- SG-MOE = scratchpad/sgl/inkling2_moe.py
- SG-LOOPK = scratchpad/hfdisc-src/inkling2_loop.py (python/sglang/kernels/ops/elementwise/inkling2_loop.py @ffc106df, fetched with gh api)
- SG-SCV = scratchpad/hfdisc-src/inkling2_sconv.py (python/sglang/srt/models/inkling_common/inkling2_sconv.py @ffc106df)
- BASE-CFG / BASE-HQ / BASE-GEN = Base repo config.json, hf_quant_config.json, generation_config.json (fetched, ~kB each; weights NOT downloaded)

---

## 1. Priority threads (read in full)

### [thinkingmachines/Inkling-2-Mini-Base#3](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/discussions/3) 28-arm TPU/GPU study (kvnloo, 2026-12-17; reply nikkikaelar 2026-12-20)
What it says (all [unverified], JAX on 4x TPU v6e / 4x A100, n=62 tasks for varloop arms, n=35 for Base post-training arms):
1. **sparse_pass_mask**: when token t exits at pass p_t and a later token runs pass p>p_t, *mask* t's slot in pass p's KV instead of copying KV(+ShortConv) from p_t. Macro 53.4% vs 45.6% (kv_carry) at mean_k=1.06; NIAH-4K 45.5% vs 18.2%; 15.55 vs 18.65 ms/tok. **Model: TML-d24-varloop-research, not Base.** Ladder: L4 (changes the model; Base is non-varloop and must run 3 passes).
2. Adaptive policies with sparse_pass_mask: P5 linear probe (2304x1) on hidden state at mean_k 1.06 → 66.8% macro vs U3 66.5%, 1.53x faster; P3 phase-aware (K=3 in `<|content_thinking|>`, K=1 in `<|content_text|>`) 67.5% macro, 1.14x. Varloop only. L4. n tiny (35 dev prompts for probe fit; 11 NIAH items per cell → 1 item = 9.1pp).
3. "min(K_pre,K_dec) ≥ 3 for long-context retrieval"; HumanEval/Math saturate at K=2. Varloop only. L4.
4. Halting signals: −cos_drift inverted (AUC 0.293); MessageController gain RMS flips sign pass2→pass3; "flipping the Pass-2 controller sign live lifted accuracy +3.6pp". Varloop. L4.
5. **Base-relevant**: post-training Base (2x2 SFT x GRPO with routing replay R3): freezing loop controllers (`peft_attn`) best; SFT that adapts MessageController+AttnRes caused 2-token EOS collapse (`system<|endoftext|>`) on 4K NIAH. **Cross-track: Base keeps cos_drift(p2→p3)=0.755-0.786 vs varloop 0.052-0.056 (~14-15x)**, i.e. Base passes do NOT converge to a fixed point; pass 3 is a large move. [unverified], directly relevant to interp (ix-interp) and to any "2-pass draft" idea (GAP-SPD-03).
- Reply (nikkikaelar): controllers live on layers 6..17 which include globals 11 and 17 [S: matches BASE-CFG loop_config core_start 6, core_end 18 and the global set {5,11,17,23} in spec/refmath.md:12]. Asks whether drift concentrated in k/v controllers at 11/17; no answer.
- Scripts/receipts "happy to share"; none linked. Not reproducible as posted.

### [thinkingmachines/Inkling-2-Mini#108](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/108) fixed loop gates (Max-ng, 2026-12-19)
Replaces per-token MessageController (rank-64 down, gain, forget) with fixed per-channel gate vectors fit by closed-form least squares (method from arXiv 2409.14199). Repo card read: https://huggingface.co/Max-ng/Prime-Inkling-2-Mini-GGUF (README) [S for what the card claims]:
gate MACs/token 56.6M → 0.44M; gate weights 108 MiB → 1.69 MiB; M3 Max decode 33.6 → 37.8 tok/s (+12.5%); RTX 3090 90.9 → 95.3; held-out 128/130 → 130/130 (thinking on, greedy), 258/486 → 264/486 (thinking off); **WikiText-2 loss 2.576 → 2.599 nats (+0.023)**. Instruct model, IQ4_NL GGUF (already lossy base). Needs a forked llama.cpp.
- Ladder: **L4** (changes the model; loss goes up). Accuracy "gain" on n=130 is within noise (2 items).
- Cross-check: the real controller is h = bf16(down · [RMSnorm(dest) ‖ RMSnorm(message)]), out = (1−tanh(h·forgetᵀ))·dest + tanh(h·gainᵀ)·message [S: SG-LOOPK:33-34 (both RMS norms), :149 (blend), :183-190 docstring]. So the "56.6M MACs" order is plausible: per controller 2·2304·64 (down over 4608 inputs) + 2·2304·64 (gain+forget) ≈ 0.59M MAC, x4 streams x12 layers x2 passes ≈ 57M [E, my arithmetic; matches their 56.6M]. **For us gate compute is ~1% of 5.4B active MACs [E]; the +12.5% they saw is a llama.cpp launch/kernel-overhead effect (cf. #30: an unoptimised message_gate kernel was 70% of all kernel time), not FLOPs.** Lesson: make the controller kernel fused and cheap; do not change the math.
- Interp tangent: a fixed-gate fit is a cheap probe of how input-dependent keep/gain really is (Goodfire's keep/gain analysis). FAST-mode candidate only.

### [thinkingmachines/Inkling-2-Mini#93](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/93) 4.27x prefill (fsn007 "SculptAttention", 2026-12-04)
155 s → 37 s prefill at 660K on one H200, "without retraining". Decode KV footprint unchanged. Accuracy: 30 long-context cases (LongBench v2, MRCR v2, AA-LCR) "no substantial degradation"; MRCR 0.397 → 0.647 "may be sampling noise". **Exact ID retrieval and perplexity not validated** (author's own words). Method not described in the thread (zenodo paper + github linked, not opened). Ladder: **L4 at best, unknown** (a prefill-only attention approximation changes the KV written, so it changes decode too). [unverified]. A 64% relative MRCR jump from an "approximation" on 30 cases is a red flag for noise, not a gain.
- Rest of thread: soilore promoting "BAGUET" lossless KV offload [unverified, advertising].

### [thinkingmachines/Inkling-2-Mini#106](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/106) n-grams (sometimesanotion; reply nikkikaelar)
Question about bolting n-gram embeddings onto Mini. Reply: Qwen4's n-gram table is pretrained-in; splicing one in needs continued pretraining; Inkling is AR looped not diffusion; `mtp_config` is a 3-layer MTP head (instruct). No measurements. Nothing about n-gram *speculative drafting* (our GAP-SPD-01). No technical content for the engine.

### [thinkingmachines/Inkling-2-Mini#97](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/97) "Reasoning Loops" (slayton1213 + 5 replies)
Instruct-only behaviour: agentic reasoning loops "family-wide", in abliterated and fine-tuned variants, all thinking levels; sampling doesn't fix; harness-side caps do. Replies: lower reasoning budget; `max_turn_output=8192`. No engine-relevant data. Related evidence elsewhere: [thinkingmachines/Inkling-2-Mini#80](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/80) IFBench at **temperature 0 looped on 111/300 prompts (score 49.3) vs 7/300 hitting the cap at T=1.0 (73.3)** [unverified but with dataset link]; [thinkingmachines/Inkling-2-Mini#64](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/64) deterministic loops at t=0, near-tie next-token (0.45 vs 0.36) between reopening thinking and emitting the call; [unsloth/Inkling-2-Mini-GGUF#7](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/7) (anvme) one short prompt looped at T=0; [thinkingmachines/Inkling-2-Mini#65](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/65) "default chat template can loop at temperature 0". **Implication for us (Base, no chat template): greedy is a legitimate exact-mode test setting, but long greedy runs may degenerate into repetition; golden vectors must be short or teacher-forced, and "loops" in our output are not evidence of an engine bug by themselves.**

### [thinkingmachines/Inkling-2-Mini#99](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/99) Inkling family 4-way comparison + "six hidden traps" (alexmv2025, 41K chars) and [thinkingmachines/Inkling-2-Mini#30](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/30) Mini C++/CUDA port (same author)
Own C++/CUDA engine on one RTX 5090. Engine-relevant claims and my verification:
| Claim | Ladder | Status |
|---|---|---|
| Passes 1 and 2 restart from the pre-loop hidden state and block stack; later passes see earlier ones only via messages + own KV/conv | L0 semantics | **Verified** [S: SG-M:369-374 resets `Inkling2AttnResState(self.attn_res, prelude_partial, list(prelude_blocks))` each pass_idx>0; spec/refmath.md:225 already says this] |
| Messages = single-head attention over the PREVIOUS pass's block states, skipping the one re-stated state, plus its final partial | L0 | **Verified** [S: SG-M:370 `bank = (*state.blocks[len(prelude_blocks)+1:], state.partial)`] |
| MessageGate (1−tanh(forget))·h + tanh(gain)·msg, rank 64, applied after depth mix, before input norm | L0 | Blend **verified** [S: SG-LOOPK:149]; controller input is bf16 RMS-normed (dest, message) concat [S: SG-LOOPK:33-37, :186-189]. "before input norm" placement not checked |
| Router: sigmoid scores, bias used **only for top-k selection**, weights = unbiased scores renormalised to 1, x route_scale 8 | L0 | Consistent with SG-MOE:136-138 (`route_topk(partials, bias)` then `renorm_topk_logits_scaled(logits, ids, …)`); whether `logits` returned are bias-free not read in route_topk source → **partial** |
| Expert = tanh(g/4)·4 · sigmoid(g_uncapped) · tanh(u/25)·25, accumulated FP32 | L0 | **Verified**: sigmoid taken on the UNCAPPED gate [S: SG-MOE:80-89 docstring "with the sigmoid of the uncapped gate", sigmoid computed at :84 before the cap at :86] |
| w13 is row-interleaved [gate0, up0, gate1, up1…]; splitting in halves keeps bytes/amax but gives ppl 12 881 vs 30.4 | L0 layout | Interleave **verified** [S: SG-M:53 `inference_moe_w13_interleaved=True`, SG-MOE:376-398 `gate_up_interleaved`; spec/refmath.md:159]. The ppl numbers are theirs (Small) [unverified] |
| `attn_res.attn_queries.i` belongs to layer i+1 (layer 0 has no attention mixture) | L0 layout | [unverified] here; must be pinned by ix-weights test |
| Cross-pass queries merged to [12][4][2304] in [q,k,v,mlp] order | layout | [unverified] |
| Short conv (conv(x)+x)/sqrt(k+1); dynamic taps on global layers with /sqrt(2k+1); "convolve then clip, not clip then convolve" | L0 | k=4 → 1/√5 matches spec/refmath.md:102 [S SCK:433 via refmath]; dynamic static_w + weight_proj [S: SG-SCV:42-55, :91-97]. /sqrt(2k+1)=1/3 on dynamic not re-checked |
| Log-scaling floor 8192 (not Small's 128 000) | L0 | **Verified** in spec/refmath.md:12 from config [S] |
| Expert NVFP4 global scale = amax/2688 | L0 | **Verified** (2688 = 6·448, spec/refmath.md:169, 289) |
| MXFP8 "ue8m0 exponent per 32" | layout | BASE-HQ says `weight_block_shape [32,32]` (2-D 32x32 blocks) and activation block 32 [S, BASE-HQ group 4]. "per 32" is ambiguous; spec/refmath.md:271 keeps row-replication open |
| `loop_config` only in text_config; reading num_hidden_layers alone gives 24 visits and fluent wrong output | trap | config placement **verified** [S: BASE-CFG text_config.loop_config = {core_start 6, core_end 18, num_passes 3, gate_rank 64, is_varloop false}] |
| `is_varloop` never branches in transformers 5.24 inkling2_loop | n/a | [unverified]; SGLang does branch on it for configure_loop (spec/refmath.md:24) |
| Residual stream reaches ~1e5-1e6 in **Inkling v1** (952B), FP16 overflowed at 5 points, fix = FP32 residual | numerics | [unverified], and it is v1, a different architecture. Our risk: any fp16 (not bf16) accumulator on the residual/AttnRes path. Mini numbers not given |
| Dense BF16 → FP16 widening: 0.33-0.40% land in fp16 subnormals, ~1e-6 underflow (Small) | L4 | [unverified]; says: never widen bf16 weights to fp16 in exact mode |
| 6.10 → 34.10 tok/s from (a) expert residency, (b) message_gate_down kernel 416 → 7.1 µs (was 70% of kernel time, thread-0 serial sum), (c) router 120 → 28.8 µs; (b),(c) bit-identical rewrites (no reduction-order change) | perf | [unverified]; logits hash unchanged claimed |
| After fixes, decode is kernel-bound: matvec 15 504 launches x 10.3 µs, depth_mix 6 120 x 13.7 µs per 32 tokens | perf | [unverified]; i.e. ~485 matvec + ~190 depth-mix launches per token [E]. AttnRes (depth mix) is a first-class kernel cost, cf. llama.cpp #32846 (21% of prefill) |
| varloop sweep: 1/3/5 passes → 100.8 / 48.2 / 33.5 tok/s; 1 pass fails "Paris" | L4 | [unverified]; varloop only |
| Base(v1)/Small/Mini BOS none, EOS 200006 | tokenizer | For **our Base**, generation_config eos = **199999**, pad 199998 [S: BASE-GEN]; BASE-CFG top-level eos_token_id 199999 [S]. The 200006 value is instruct (`<|content_model_end_sampling|>`) |
| Mini ships a 0.59 GiB `mtp.safetensors` not listed in the index | layout | Base has **no** mtp.safetensors and no mtp_config [S: HF API sibling list for Base: config.json, generation_config.json, hf_quant_config.json, model-00001-of-00001.safetensors, index, processor_config.json, special_tokens_map.json, tiktoken/tokenizer.model, tokenizer.json, tokenizer_config.json; BASE-CFG has no mtp_config]. Base also has **no chat_template.jinja** |
| Source goldens captured by running transformers inkling2_loop on CPU, bf16, 64 threads, ~0.9 s/token | ref speed | [unverified]; data point for GAP-CPU-04/GAP-MOD-08 |

### [thinkingmachines/Inkling-2-Mini#98](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/98) Swift 6 / Core AI ports, "68.8 tok/s lossless" (alexpospekhov + nikkikaelar)
- Pure Core AI build, M3 Max 48 GB: 68.8 tok/s "lossless with DFlash 2"; mlx-swift 65.7 tok/s; 768K sparse ctx at 52.5 tok/s; INT8 KV 768K in ~14 GB. [unverified]
- I opened the blog (https://huggingface.co/blog/alexpospekhov/inkling-2-mini-apple-silicon): **"Dense projections for embeddings, attention, and the output head are quantized from BF16 to symmetric Q8 with group size 64"** — so "lossless" means only "experts untouched + rejection-sampled speculation". Ladder: L4 (Q8 dense) + L2 (spec). It also says measured M3 Max sustained DRAM 361 GB/s and *projects* (roofline, not measured) M4 Max ~495 GB/s and ~90-104 tok/s [unverified projection]. Speculation uses the instruct DSpark/DFlash head; **Base has no draft head**.
- **Post-hoc pass-3 early exit breaks**: KL 0.82-0.96 even on confident tokens; gating p2_max ≥ 0.99 qualifies only 10% of tokens and still 4.2% top-1 disagreement (KL 0.175); ungated 68.3% top-1, KL 0.8185 (240 tokens). [unverified, instruct]. Consistent with Base #3's cos_drift ~0.76. **Strong prior against GAP-SPD-03 (2-pass self-draft) being useful on Base.**
- Dynamic top-p over experts (4-8 active, mean 6.24): KL 0.0215, 95.8% top-1 (192 tokens). L4.
- nikkikaelar: varloop vs Mini diff = is_varloop, tool_call_author_name_mode, top-level dtype missing; 1,244 tensors, total 19,525,870,752 bytes identical [unverified; matches our "1244 tensors, 19.5 GB" fact]. Instruct `mtp_config.target_layer_ids = [5, 23, 41, 48]` (visit indices on the 48-visit unroll; 48 = final-norm sentinel) [S-consistent: SG-M:330-336 validates target ids as sorted visits + sentinel num_visits].

### [thinkingmachines/Inkling-2-Mini#100](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/100) MacInfer (C++/Metal 4)
Runs official NVFP4/MXFP8 directly on Metal, keeps hot experts in RAM and streams the rest from SSD; M5 Pro 24 GB: ~25 tok/s decode, ~19 tok/s at 31K. [unverified]. Relevance: an existing Metal 4 NVFP4 decoder to read for GAP-GPU-04/GAP-MOD-02; expert-streaming is irrelevant on 64 GB.

### [thinkingmachines/Inkling-2-Mini#77](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/77) Qs on loops
TML staff (marstin-thinky) points to the varloop model card (https://thinkingmachines.ai/model-card/tml-d24-varloop-research/). No new data. Not opened (out of my source family).

---

## 2. Other technical threads (read; key content only)

**Mac / Apple Silicon data points (closest to our machine)**
- [thinkingmachines/Inkling-2-Mini#81](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/81) → blog https://huggingface.co/blog/reflexivity/fast-inkling-2-mini-1m-context-on-metal-and-cuda (opened, read fully). **Same machine class: M4 Max 40-core, 64 GB.** Claims [unverified]: (a) IQ4_NL weights (lossy) + Q8 DSpark + int8 KV; (b) one MTLCommandBuffer + one serial encoder for all 48 visits, **no memoryBarrier calls**, relying on the serial encoder's hazard tracking: target-only 47.7 → **65.8 tok/s** (+37.8%); ~500 kernel launches/token; (c) fused Q/K/V/Gate/Rel/Sink/ShortConv projections (8,664 rows) into one kernel; (d) llama.cpp OOM past 96K on a 64 GB Mac; (e) 40 SWA + 48 ShortConv states in rings = constant 0.33 GiB; global KV 36 KiB/tok fp16 incl. one DSpark global slot (so 32 KiB/tok target-only, consistent with our spec); (f) global layers have no RoPE so K may be multiplied by any invertible 128x128 M and Q by M^-T: exact in R (L0) as a transform, but their use is with q8 (L4): "exec-gauge-q8" Hadamard + int8 → 0.0012 nats/tok KL, 99.51% top-1; d64 SVD distillation → 9.56 KiB/tok (L4); (g) **M4 Max decode becomes KV-bandwidth-bound past ~48K**; they switch plan at T=49,152; 40.8 tok/s at 128K, 12.0 tok/s at 1M; "586 GB/s fp16-equivalent attention bandwidth" (compressed, so not a DRAM measurement); (h) MoE verify at M=8: **50.5-50.8% of active experts get exactly 1 token**; 8 tokens hit 38-52 distinct experts; consecutive passes of the same physical layer reuse 53.5-56.2% of active experts; (i) DSpark Markov head off → acceptance −20-25pp; fixed K*=4 on M4 Max; (j) llama.cpp disables spec decode on Inkling because rejected drafts overwrite ShortConv state in place; they use a 32-slot conv ring indexed pos mod 32 to rewind in O(1).
  Relevance: GAP-COM-03 (bar), GAP-SPD-04 (expert-union: 38-52 of 128 at k=7 [unverified]), GAP-GPU-05 (barriers), F-PLAN (the ~48K crossover vs our ~60K [E]).
- [thinkingmachines/Inkling-2-Mini#50](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/50) Splash 1.7.2 on M5 Pro 48 GB: native NVFP4 decode 72.2 tok/s short, 61.7 at 17.6K; prefill 1,546 tok/s at 2K, 1,335 at 31K. M3 Max UD-Q4_K_M 59.5 tok/s. Spec decode active. [unverified]
- [thinkingmachines/Inkling-2-Mini#65](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/65) Mac Studio **M4 Max** 128 GiB, oQ4e-mtp 4-bit MLX, oMLX 0.8.3: 59.8 tok/s prose, 91.6 JSON/code (with MTP), 16.1 GiB peak. [unverified, lossy, spec]
- [thinkingmachines/Inkling-2-Mini#8](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/8) M4 Max MBP ~40 tok/s with oq4e MLX. [unverified]
- [thinkingmachines/Inkling-2-Mini#11](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/11) NetProjects MLX builds: "4-8bit lossless" (experts kept) gives **98.4% same next token vs transformers** (not 100%: dense path differs), greedy text identical; inkling2-mlx v0.2.9 on M5 Max 64 vs 36 tok/s at 1K, 58 vs 40 at 16K. [unverified]
- [thinkingmachines/Inkling-2-Mini#28](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/28) MTPLX 2.13 on M5 Max: 128.8 tok/s 4-bit + draft head; official weights 103.8 tok/s; 2.13.0 crashed on M1/M2 Max: "Thread group size (800) > max threads per threadgroup (704)" [unverified] → trap: query maxTotalThreadsPerThreadgroup per pipeline, never hard-code.
- [thinkingmachines/Inkling-2-Mini#48](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/48) mlx_lm on Mac: 31.4 tok/s, prompt 380 tok/s (version unspecified). [unverified]
- [thinkingmachines/Inkling-2-Mini#84](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/84) Longbolt (Rust + hand Metal) on "16 GB M6": Q2_K_XL GGUF, 33 tok/s; "first 16 TFLOP/s matrix benchmark was an optimizer artifact, real 5"; "seven ways of speeding up expert dequant changed nothing"; KV q8_0/q4_0 only on 8 global visits, SWA rings 1K; disk prefix cache of 16K blocks of global K/V + ring checkpoints keyed by token-prefix hash. PPL 1024-2047: f32 KV 4.440, q8_0 4.42-4.43, q4_0 4.42-4.45. [unverified]
- [unsloth/Inkling-2-Mini-GGUF#7](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/7) (audenvenn, Mac mini M6): **llama.cpp Metal returns false for NVFP4 matmul → NVFP4 experts run on CPU**; default 2 threads from hw.perflevel0 (llama.cpp #29782); UD-Q3_K_XL 15.5 tok/s vs IQ3_XXS (no NVFP4) 33.6 tok/s; pp 28.6 vs 319. [unsloth/Inkling-2-Mini-GGUF#19](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/19) same on M2 Max (~10 tok/s, 640% CPU), Unsloth's macOS build runs NVFP4 on Metal. → **GAP-PERF-01: mainline llama.cpp NVFP4 GGUFs are not a fair Metal baseline; use a non-NVFP4 GGUF or Unsloth build.** [unverified]
- [unsloth/Inkling-2-Mini-GGUF#28](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/28) M5 Max llama.cpp b12721: q8_0 KV + 4 slots: 131K→43 GB, 262K→62 GB, 524K→101 GB wired, i.e. ~146 KB/token. **Inconsistent** with anvme's 16.6 MiB/1K tokens ([unsloth/Inkling-2-Mini-GGUF#7](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/7)) and with 8 global visits x 2 x 8 x 128 x 1 B ≈ 16 KiB/token [E]. Likely llama.cpp allocating SWA visits at full length under --kv-unified or multi-slot [E, unverified]. DSpark n-max 2: 61% accepted, 55 tok/s short; 4 parallel agents slower than serial (prompt 380 → 110 tok/s).
- [unsloth/Inkling-2-Mini-GGUF#47](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/47) MacBook Air M4 16 GB Ollama: empty responses from template/stop-token mismatch; ~16.2 tok/s Q2_K_XL. Instruct template issue only.

**KV/memory sizing**
- [unsloth/Inkling-2-Mini-GGUF#7](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/7) anvme: q8_0 KV = **16.6 MiB per 1K tokens** → ~17 KB/token incl. q8 scales [unverified]; consistent with our spec "Global KV ~32KB/token bf16" [E-check: 8 visits x (K+V) x 8 heads x 128 x 2 B = 32 KiB]. Never put KV in RAM: copied to GPU every token. "--n-cpu-moe / --fit don't know about the loop and evict looped layers' experts first."
- [unsloth/Inkling-2-Mini-GGUF#20](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/20) anvme: Unsloth commit 6510f1f reserves a **dense relative-bias buffer over the whole cache** for ubatches ≤32 tokens; compute buffer grows ~10 MiB per 1K context (10.7 GiB at 1M). The relative bias only exists for distances < rel_extent=1024 (spec/refmath.md:14), so a full-length dense bias is pure waste → trap.
- [unsloth/Inkling-2-Mini-GGUF#2](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/2) Quidow: layer-split computed over 48 visits while weights exist for 24 → GPU0 got 20 GiB weights, GPU1 0.9 GiB; compute buffer 26 GiB at 262K/-ub 512 (dense rel-bias, Unsloth PR #385). nonetrix: loader requested 714 of 734 tensors — the 20 `blk.N.ffn_gate_up_exps.scale` per-expert scales (layers 0-19) were skipped → garbage. [unsloth/Inkling-2-Mini-GGUF#9](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/9): expert .scale must be applied for every weight type (llama.cpp #32669) and loop slots must share weights *after* the scale pass (#32704), else MoE garbage. [thinkingmachines/Inkling-2-Mini#24](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/24): without #32704 "loop passes 2/3 lose their per-expert NVFP4 scales".
- [unsloth/Inkling-2-Mini-GGUF#17](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/17) quantized KV *increased* memory in llama.cpp because of compute-buffer growth. [unsloth/Inkling-2-Mini-GGUF#32](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/32) 128K ~14 GB on ROCm vs ~4 GB Vulkan (no detail).
- [thinkingmachines/Inkling-2-Mini#26](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/26) lulakien (vLLM on 3090s): three image kernels (`moe_align`, fused embedding, `conv_mix`) exist only for sm_100 and **fail silently on Ampere: no error, garbage MoE routing**; vLLM reserves in-flight room per SWA/conv cache, async scheduling doubles it (~2.4 GiB/request).
- [thinkingmachines/Inkling-2-Mini#9](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/9) SGLang on RTX PRO 6000: DSpark mean accept length 2.71 chat, 2.27-2.38 at 20-120K prompts; FP8 KV fails with fa4 (dtype mismatch q bf16 vs k fp8). [thinkingmachines/Inkling-2-Mini#36](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/36): fp8 KV ≈ 20 KiB/token in vLLM [unverified].
- [thinkingmachines/Inkling-2-Small#9](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/9) benblaine (Small, independent hardware study): **NVFP4 stored layout confirmed from bytes: two E2M1 codes per byte, earlier element in the LOW nibble; weight = code x block scale x per-expert amax / 2688**; block-scaled dot product checked bit-for-bit vs a reference on a real expert (1,589,011 vectors, 0 mismatches); 1.24x unexplained gap between vLLM's reported KV size and config-derived bytes. [unverified; Small, same codec family]. Partially answers spec/refmath.md:174/270 "nibble order inferred, unverified".
- [thinkingmachines/Inkling-2-Small#15](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/15) RightNow-AI B300 kernels (Small): batch invariance 0/599 rows differ at 64 vs 1 rows/step; **NVFP4 activation quantizer must match the reference bit for bit, needs an exact row-max exchange when sharded**. [unverified]. Confirms activations are quantized (W4A4) in the reference path; see §4.

**Numerics / exactness**
- [thinkingmachines/Inkling-2-Mini#4](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/4) **aurick (TML) 2026-12-07: "Inkling 2 models were natively trained in NVFP4, so the published weights are in fact the original … We do not have a 'private' version of bf16 weights."** [S: TML staff statement on HF]. [ggml-org/Inkling-2-Mini-GGUF#3](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/3) quotes the TML news page: NVFP4 in experts on all forward passes from pretraining through RL; final 4 layers MXFP8; "no conversion loss". [S-quote; page not opened by me]. → Experts as stored are the ground truth; BF16 upcasts are not "more exact".
- [unsloth/Inkling-2-Mini-GGUF#9](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/9) Witherhoard: "trained using NVFP4 weights and MXFP8 KV cache quant" (reddit link) [unverified]. If true, the bf16-KV reference is itself off-training-distribution. New gap.
- [thinkingmachines/Inkling-2-Mini#29](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/29) mgaruccio (Intel B70 vLLM plugin): top-1 vs transformers-CPU (experts dequantized to fp32) 99.4% over 4,174 teacher-forced positions; BF16 noise floor top-1 0.9938; log-prob diff median 0.00017, p95 0.024 (bf16 vs fp32 CPU noise p95 0.029). F3zz1k fork: **greedy output differed between identical runs in 9/12 cases (oneDNN fp32 matmul nondeterministic without a flag)**; fixed later. FP8 KV + sparse conv history matched 864/864 greedy ids dense vs sparse; DSpark verify-k schedule per batch size (7 at 1-2 reqs, 3 at 3-32) is lossless (prefix verification) and +11-19% throughput. [unverified]
- [thinkingmachines/Inkling-2-Mini#78](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/78) T4 Triton: DSpark k=1..3 **100% token-identical to greedy**, but net slower (32.1/31.7/29.1 vs 41.0 tok/s) because of extra expert fetches across 48 visits [unverified]. Contrast vLLM #70267 (DSpark greedy differs) in community-index.
- [thinkingmachines/Inkling-2-Mini#18](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/18)/[thinkingmachines/Inkling-2-Mini#33](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/33) cortiq: WikiText-2 ppl 9.057-9.058 vs 8.944 for transformers f32 (q4tp experts + GPTQ dense; L4); CUDA/Vulkan/Metal agree within 0.1%; MacBook Air M4 Metal 21.5-25.0 tok/s. Cites transformers PR #51050 as the f32 reference. [unverified]
- [thinkingmachines/Inkling-2-Mini#60](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/60) PRIME-Quant: uniform 2-bit error compounds over 3 passes; promoting layers 5,8,9,11,12,14,15,16 to 4-bit halves KL (0.1138 → 0.0542). Note ref PPL 2.1416 is against a "BF16 52.8 GB" upcast. L4. [unverified]
- [thinkingmachines/Inkling-2-Mini#66](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/66) MXFP4_MOE ppl 8.1666 Vulkan / 8.1662 Metal but 8.4155 on Blackwell CUDA (native FP4 tensor-core path is a precision trade) [unverified] → backend-specific numerics are real for this model.
- [thinkingmachines/Inkling-2-Mini#1](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/1) PR: config declared dtype only in text_config → transformers loads float32 (105 GB). Base config has top-level `dtype: bfloat16` [S: BASE-CFG top-level keys: dtype, architectures, model_type, eos_token_id, text_config, vision_config, quantization_config].
- [thinkingmachines/Inkling-2-Mini#52](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/52) card check: 26,388,646,440 params; Mini's 1M context lives in `mtp_config.max_position_embeddings`; text_config has no max_position_embeddings [unverified for Mini]. **Base text_config has no max_position_embeddings either** [S: BASE-CFG]. So Base's max context is not stated in config.
- [thinkingmachines/Inkling-2-Mini#51](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/51) nootxlm: transformers router reads num_experts_per_tok at init; renormalises over the selected set then x route_scale, so k=9/10 keeps total scale. L4 if changed. [unverified vs transformers; consistent with SG-MOE:136-138]
- [ggml-org/Inkling-2-Mini-GGUF#9](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/9) llama.cpp builds b12828-b12843 silently degraded output (worse SVG) until b12859; **silent quality regressions between builds** [unverified]. b12849 fixed a CU_CHECK infinite loop.
- [unsloth/Inkling-2-Mini-GGUF#33](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/33) Intel Arc B580 Vulkan coopmat: blank output at T=1, "!!!!" at T=0 = **NaN logits picking token id 0**; CPU fine; disabling coopmat fixes. [unverified]
- [unsloth/Inkling-2-Mini-GGUF#7](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/7)#12 anvme: llama.cpp #32755 garbage output when looped experts run on CPU, fixed in #32807 [unverified, not opened].
- [unsloth/Inkling-2-Mini-GGUF#29](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/29) UD-Q8_K_XL: NVFP4 experts (4.4998 bits/param measured from offsets) + MXFP8 upcast to BF16; Unsloth: MXFP8→FP8 is not lossless, so upcast. NVFP4 file 32% faster decode, 2.5x slower prefill on R9700 vs Q8_0 experts [unverified].
- [thinkingmachines/Inkling-2-Mini#62](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/62) chat template renders `content: [{type:text,text:""}]` differently from `""` (instruct only; Base has no template).
- [thinkingmachines/Inkling-2-Small#8](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/8) Small port notes (same author as #99): attention scale head_dim^-0.5 in v2 vs 1/head_dim in v1; "no QK-norm"; k L2-clip weight-free, q has learned per-head scale applied first; v RMS-normalised without scale; log-scale from position 128 000 on Small (8192 on Mini). EOS 200006 vs endoftext 199999 for the instruct; chat template appends no assistant opener. [unverified]
- [thinkingmachines/Inkling-2-Mini#96](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/96) SkyRL (eatang): transformers Inkling2Loop eager-only; FlexAttention with dense [S,S] mask = 128 GiB at 131K; recompiles per length → silent eager fallback; fixed with per-128-block masks and dynamic shapes; fused chunked LM head handles softcap and masks padded vocab. [unverified]
- [thinkingmachines/Inkling-2-Mini#59](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/59) SkyIsNotGreen: 23M-param inkling2_loop trained from scratch: 3-pass model best at 3 passes (ppl 36.61; 1 pass 52.81; 4 passes 37.42); 1-pass model does not benefit from extra passes; **zeroing block-bank queries 38.92 → 381.05 ppl; message gates zeroed → 56.41; shared message read zeroed → 39.53**; on the released 26B, loop 3 is the only depth that answered a 32K needle (loops 2 and 4 0/3); zeroing attention sinks +6-8% ppl. Repo github.com/sky-is-green/inkling2-loop-forensics @d3d7d78; dataset SkyIsNotGreen/inkling2-loop-forensics. [unverified]. **Directly reusable as interp baselines (ix-interp).** Says 4-pass penalty on 26B is +52% [unverified].
- [thinkingmachines/Inkling-2-Mini#67](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/67) SAEs: layers 3, 8, 11, 14, 17, 21; 32,768 features, k=32; looped layers encoded per pass; repo mm1m1/inkling-2-mini-saes (instruct). [unverified]. Interp resource.
- [thinkingmachines/Inkling-2-Mini#63](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/63) reasoning effort is a numeric system-prompt line (none 0.0, minimal 0.1, low 0.2, medium 0.7, high 0.9, max 0.99) [instruct template; not applicable to Base].
- [thinkingmachines/Inkling-2-Mini#12](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/12) TML staff Global-MMLU-Lite per language (instruct) [S: staff post].

**Throughput reference points on other hardware (all [unverified], mostly lossy and instruct with DSpark)**: RTX PRO 6000 cortiq 220 tok/s (298 DSpark) [thinkingmachines/Inkling-2-Mini#33](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/33); RTX 3090 vLLM 91 tok/s plain, 112-147 DSpark [thinkingmachines/Inkling-2-Mini#20](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/20); 2x3090 313 tok/s code with DSpark [thinkingmachines/Inkling-2-Mini#26](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/26); RTX 5090 own engine 34.1 tok/s fp16-dense [thinkingmachines/Inkling-2-Mini#30](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/30); B70 57 tok/s plain [thinkingmachines/Inkling-2-Mini#29](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/29); Jetson Thor 41 tok/s at 131K [thinkingmachines/Inkling-2-Mini#55](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/55); T4x2 41 tok/s [thinkingmachines/Inkling-2-Mini#78](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/78); seppia claims 1M ctx in 22.4 GiB with 2-bit KV [thinkingmachines/Inkling-2-Mini#102](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/102).

## 3. Non-technical threads (read; no engine content)
Inkling-2-Mini: #2 (TML: checkpoint is mixed NVFP4/MXFP8), #3, #5, #6, #7 (degenerate repetition at long context, SGLang), #10, #13, #14 (vision reasoning loops; sm120 speculator fix), #15, #16, #17, #19, #21 (ask_user tool call dropped, vLLM+SGLang), #22, #23 (request for cheap interp tools; quotes TML monitorability section), #25, #31, #32, #34, #35, #37 (SGLang XPU recipe), #38, #40, #41, #42 (MS-MoE expert subset per query, L4, 16 GB M1 10 tok/s), #43, #44, #45 (agent loop transcript), #46, #47, #49, #53 (lossless repack of GGUFs), #54, #56, #57, #61, #64, #68, #69 (template speed PR), #70, #71, #72, #73, #74, #75, #76, #79, #82, #83, #85, #86, #87, #88, #89, #90, #91, #92, #94 (vLLM image lacked sm_90 kernels; use nightly), #95, #101, #103, #104, #105, #107, #109.
Inkling-2-Small: #1, #2 (vLLM Hopper unsupported at launch), #3 (Hub param count via modelopt quantization_config), #4, #5, #6, #7, #10, #11, #12, #13, #14, #16, #17, #18, #19, #20, #21, #22.
ggml-org: #1, #2, #4, #5, #6, #7, #8 (NVFP4 vs IQ4 SVG), #10.
unsloth: #1, #4, #5, #11, #12, #13, #14, #15, #16, #21, #22, #23, #24, #30, #31, #34, #35, #36, #37, #38, #48, #49, #50, #51, #52, #53 (low-bit quants equal on coding tasks, L4), #54, #55, #56.
Base: #1 (thanks), #2 (FastGPU sizing: 26.39B params = 20.38B U8 NVFP4 + 4.08B F8_E4M3 + 1.93B BF16 [unverified census]).

## 4. Base-specific facts verified from the Base repo itself (not from threads)
- generation_config: do_sample true, temperature 1.0, eos 199999, pad 199998 [S: BASE-GEN].
- config: top-level dtype bfloat16, eos_token_id 199999; quantization_config {modelopt, NVFP4}; loop_config {core_start 6, core_end 18, num_passes 3, gate_rank 64, is_varloop false}; no mtp_config; no text_config.max_position_embeddings [S: BASE-CFG].
- hf_quant_config parameter groups [S: BASE-HQ]: (1) 74 tensors (attn_res queries etc.) compute/output **float32**; (2) 993 tensors bf16; (3) 40 NVFP4 expert tensors (layers 0-19 w13/w2) with **required_activation_quantization {amax_type per_token, block_size 16, format nvfp4_e2m1, rounding nearest, scale_dtype float8_e4m3fn, scale_selection_rule fouroversix_mae}**, weight_block_shape [1,16], weight_scale_format amax_denominator; (4) 8 MXFP8 expert tensors (layers 20-23) with required activation quant {block 32, mxfp8_e4m3, nearest, ue8m0}, **weight_block_shape [32,32]**; (5) unembed bf16 weights with **fwd_output_dtype float32**.
- Files: no chat_template.jinja, no mtp.safetensors [S: HF API].
- SGLang NVFP4 MoE L2 activation scale is static: act_scale = 6·448/(4·25·route_scale) sized for |act| ≤ 4·25·route_scale [S: SG-MOE:404-406]. With route_scale 8 → 6·448/800 = 3.36 [E arithmetic].

## 5. Traps distilled (for docs/research/traps.md; module mapping per spec/02-modules.md)
See structured output; each has a test idea. Highest-value: per-pass restart from prelude snapshot; message bank skips one state; sigmoid on uncapped gate; w13 interleave; per-expert scales shared across loop passes; selection-only router bias; layer-placement by visits vs physical layers; dense rel-bias over full context; SWA KV allocated at full length; conv state overwritten by rejected drafts; NaN → token 0; silent missing-kernel fallbacks; hard-coded threadgroup size; NVFP4 falling back to CPU on Metal; bf16→fp16 widening; nondeterministic matmul libraries; attn_queries index offset; unlisted mtp file (instruct only).

## 6. Coverage and limits
- Read: all 189 threads' full comment text via API (no pagination limits hit; per-thread events are complete in the API response). Very long code/SVG/traceback bodies were skimmed, not read line by line: thinkingmachines/Inkling-2-Mini#29 (traceback middle), #94 (traceback), ggml-org/Inkling-2-Mini-GGUF#8/#9 (SVG sources), unsloth/Inkling-2-Mini-GGUF#23 (SVG), unsloth/Inkling-2-Mini-GGUF#7 (#4/#5/#13 log dumps).
- Hidden comments (`This comment has been hidden`) are not readable via the API.
- External pages opened: Max-ng/Prime-Inkling-2-Mini-GGUF README; reflexivity blog; alexpospekhov blog (keyword-scanned, ~30K chars). Not opened: SculptAttention paper/repo, inkling2-loop-forensics repo, Mjolnir PR #85, TML model cards/news, llama.cpp PRs (#32704, #32669, #32755/#32807, #33062, #32218), TML-d24-varloop-research discussion #9.

## 7. Full thread index (every thread read; link, type, title, comment count)

| Thread | Type | Title | Comments |
|---|---|---|---|
| [tm/Inkling-2-Mini-Base#3](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/discussions/3) | D | 28-arm TPU/GPU study on Inkling-2-Mini-Base & TML-d24-varloop: sparse pass KV masking, 1.53x adaptive looping, | 2 |
| [tm/Inkling-2-Mini-Base#2](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/discussions/2) | D | GPU VRAM sizing for Inkling-2-Mini-Base (19.53 GB NVFP4 checkpoint): single-GPU inference and fine-tuning | 1 |
| [tm/Inkling-2-Mini-Base#1](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/discussions/1) | D | Appreciate ya'll giving this out for the community | 4 |
| [tm/Inkling-2-Mini#109](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/109) | PR | test | 1 |
| [tm/Inkling-2-Mini#108](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/108) | D | Inkling 2 Mini with fixed loop gates (no training, +12.5% decode speed) | 1 |
| [tm/Inkling-2-Mini#107](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/107) | D | Preserved in the OpenFace archive | 1 |
| [tm/Inkling-2-Mini#106](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/106) | D | How hard would adding n-grams to Inkling 2 Mini be? | 2 |
| [tm/Inkling-2-Mini#105](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/105) | D | What does it take to add LexiEngine to the readme? | 1 |
| [tm/Inkling-2-Mini#104](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/104) | PR | Add Vals Index evaluation results | 1 |
| [tm/Inkling-2-Mini#103](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/103) | D | GPU VRAM sizing for Inkling-2-Mini (20.16 GB safetensors) | 1 |
| [tm/Inkling-2-Mini#102](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/102) | PR | Add seppia to local inference frameworks | 1 |
| [tm/Inkling-2-Mini#101](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/101) | D | goodbye inkling | 3 |
| [tm/Inkling-2-Mini#100](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/100) | D | MacInfer runs Inkling-2-Mini from the official checkpoint on 24 GB Macs | 1 |
| [tm/Inkling-2-Mini#99](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/99) | D | Inside Thinking Machines’ Inkling Family (v1 → v2 → varloop): A 23× Memory-Hierarchy Spread, a 5.6× Residency  | 1 |
| [tm/Inkling-2-Mini#98](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/98) | D | Native Swift 6 & Apple Core AI ports for Mac (68.8 tok/s, untouched NVFP4/MXFP8) | 4 |
| [tm/Inkling-2-Mini#97](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/97) | D | Reasoning Loops | 6 |
| [tm/Inkling-2-Mini#96](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/96) | D | Guidance for RL fine-tuning Inkling 2 Mini at 100k to 262k tokens per sequence (8x H100) | 4 |
| [tm/Inkling-2-Mini#95](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/95) | D | Inkling-2-Mini has great reasoning, but struggles with other languages | 3 |
| [tm/Inkling-2-Mini#94](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/94) | D | Bug: Unable to start on H200 TP 1 | 4 |
| [tm/Inkling-2-Mini#93](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/93) | D | 4.27x prefill speedup on Inkling-2-Mini – sharing some independent research | 6 |
| [tm/Inkling-2-Mini#92](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/92) | D | Writes `from helpers import *` for functions the system prompt says are already defined, with the allowed impo | 2 |
| [tm/Inkling-2-Mini#91](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/91) | D | inkling mini is broken on very big complex system prompt | 2 |
| [tm/Inkling-2-Mini#90](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/90) | D | 60B model please ? | 2 |
| [tm/Inkling-2-Mini#89](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/89) | D | I'm testing it day and night, but I have a lot of problems...! | 1 |
| [tm/Inkling-2-Mini#88](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/88) | D | Refusals are WAY to strick with this one | 1 |
| [tm/Inkling-2-Mini#87](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/87) | PR | Add community evaluation results for Physical-Engineering’s Last Exam | 1 |
| [tm/Inkling-2-Mini#86](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/86) | PR | Add community evaluation results for Long-Horizon Terminal-Bench (LHTB) | 1 |
| [tm/Inkling-2-Mini#85](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/85) | D | The true benchmarks? | 2 |
| [tm/Inkling-2-Mini#84](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/84) | D | Run Inkling-2-Mini (26B) with a 256,000-token context, locally, on a 16 GB M6 machine. | 3 |
| [tm/Inkling-2-Mini#83](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/83) | D | "Thank you, officer" | 1 |
| [tm/Inkling-2-Mini#82](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/82) | D | Long reasoning in code-revision turns is mostly the whole program re-drafted inside the reasoning, not verbati | 1 |
| [tm/Inkling-2-Mini#81](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/81) | D | 3x throughput that safely hits the 1M context size on a Mac Book Pro M4 Max | 1 |
| [tm/Inkling-2-Mini#80](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/80) | PR | Add IFBench evaluation result (73.3, prompt-level loose) | 1 |
| [tm/Inkling-2-Mini#79](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/79) | D | Denials | 1 |
| [tm/Inkling-2-Mini#78](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/78) | D | Running Inkling-2-Mini on 2× Tesla T4 (sm_75) at 41.0 tok/s with custom Triton kernels | 1 |
| [tm/Inkling-2-Mini#77](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/77) | D | Congrats! Qs on Loops | 3 |
| [tm/Inkling-2-Mini#76](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/76) | PR | Update README.md | 1 |
| [tm/Inkling-2-Mini#75](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/75) | D | AIO bootable headless secure OS running inkling. | 1 |
| [tm/Inkling-2-Mini#74](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/74) | D | Overhyped | 10 |
| [tm/Inkling-2-Mini#73](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/73) | D | No Balance | 4 |
| [tm/Inkling-2-Mini#72](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/72) | D | Reasoning goes into a loop (openrouter) | 3 |
| [tm/Inkling-2-Mini#71](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/71) | D | Getting stuck in a infinite loop in reasoning stops me from using the model! | 9 |
| [tm/Inkling-2-Mini#70](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/70) | D | This model is a winner! | 5 |
| [tm/Inkling-2-Mini#69](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/69) | PR | Speed up rendering long Inkling 2 Mini tool histories | 1 |
| [tm/Inkling-2-Mini#68](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/68) | PR | Fix Inkling 2 Mini local inference links | 2 |
| [tm/Inkling-2-Mini#67](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/67) | D | Open SAEs and a steering playground for Inkling 2 Mini | 2 |
| [tm/Inkling-2-Mini#66](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/66) | D | Ran the full quant ladder (Q3_K_M → Q6_K + MXFP4_MOE) of this model on three architectures with a pinned 400 K | 1 |
| [tm/Inkling-2-Mini#65](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/65) | D | Optional "runs local" badge, plus a measured Mac run | 1 |
| [tm/Inkling-2-Mini#64](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/64) | D | Inkling 2 Mini writes tool calls as XML text and loops in reasoning, on three different engines | 5 |
| [tm/Inkling-2-Mini#63](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/63) | D | Apache 2.0 Character-Manipulation LoRA + Note on Preserving `low` (0.2) Thinking Effort During SFT | 2 |
| [tm/Inkling-2-Mini#62](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/62) | D | [chat_template] Empty text part on a tool-call turn renders an empty text message, unlike "content": "" | 2 |
| [tm/Inkling-2-Mini#61](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/61) | D | guys I think this model is RLHF-overoptimized (meaning they trained it too far on human feedback. Kimi k3 has  | 6 |
| [tm/Inkling-2-Mini#60](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/60) | D | PRIME-Quant: Running Inkling-2-Mini 100% resident on 12–16 GB GPUs (8.83 GB / 10.87 GB, 54–56 tok/s on RX 9060 | 1 |
| [tm/Inkling-2-Mini#59](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/59) | D | I reproduced Inkling 2's loop at 23M parameters. | 1 |
| [tm/Inkling-2-Mini#57](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/57) | D | Training data and steps for Inkling 2 Mini’s DSpark drafter | 1 |
| [tm/Inkling-2-Mini#56](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/56) | D | Chinese prompts: Manim code passes `size=` to `Text` (removed in Manim CE 0.12), most of a 10-point Exec drop  | 1 |
| [tm/Inkling-2-Mini#55](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/55) | D | Mjolnir: Inkling-2-Mini on NVIDIA Jetson Thor: ~40-60 tok/s decode @ 131K ctx (+26% vs stock vLLM) | 1 |
| [tm/Inkling-2-Mini#54](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/54) | D | Model options for Mac | 2 |
| [tm/Inkling-2-Mini#53](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/53) | D | Inkling 2 Mini's three files: 64.974 GB → one 16.827 GB download 🔥 | 1 |
| [tm/Inkling-2-Mini#52](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/52) | D | Card check: the 26.4B total and the 1M context, read from the files | 1 |
| [tm/Inkling-2-Mini#51](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/51) | D | Increasing num_experts_per_tok at inference time, is this supported? | 2 |
| [tm/Inkling-2-Mini#50](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/50) | D | Decent speed on Apple silicon with Splash | 3 |
| [tm/Inkling-2-Mini#49](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/49) | PR | Add evaluation results for Inkling-2-Mini | 2 |
| [tm/Inkling-2-Mini#48](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/48) | D | Keep looping | 7 |
| [tm/Inkling-2-Mini#47](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/47) | D | The easiest way to use Inkling - LexiSuite - Download my image and boot from USB or VM to explore the fastest  | 1 |
| [tm/Inkling-2-Mini#46](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/46) | D | Inkling - 2 mini on Poly Strata  For Intel Arc B70 | 7 |
| [tm/Inkling-2-Mini#45](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/45) | D | Looping | 1 |
| [tm/Inkling-2-Mini#44](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/44) | PR | Document a community Inkling 2 Mini deployment on dual Tesla T10 | 1 |
| [tm/Inkling-2-Mini#43](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/43) | D | Missing link to llama.cpp | 3 |
| [tm/Inkling-2-Mini#42](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/42) | D | Inkling 2 Mini on a 16 GB MacBook with Memory-Sparse MoE (MS-MoE): about 2x more memory-efficient | 3 |
| [tm/Inkling-2-Mini#41](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/41) | PR | Update the evaluation table | 1 |
| [tm/Inkling-2-Mini#40](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/40) | D | This is the shit, no benchmaxing | 6 |
| [tm/Inkling-2-Mini#39](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/39) | D | Inkling Hasn't Achieved True Adaptive Looping Yet — Could This Be the Breakthrough That Makes Small Models Com | 5 |
| [tm/Inkling-2-Mini#38](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/38) | PR | Update README.md | 1 |
| [tm/Inkling-2-Mini#37](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/37) | D | Inkling mini on 1/2/4 Intel B70/b65 | 2 |
| [tm/Inkling-2-Mini#36](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/36) | D | Inkling-2-Mini served on 2x RTX 5060 Ti 16 GB (SM120): full docker-compose + pp/tg/context benchmarks | 2 |
| [tm/Inkling-2-Mini#35](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/35) | D | Generate an SVG of a pelican riding a bicycle. <-- using Inkling-2-Mini-QVB8-1e-3 | 5 |
| [tm/Inkling-2-Mini#34](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/34) | D | "This model is not available in your region" | 8 |
| [tm/Inkling-2-Mini#33](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/33) | D | cortiq 0.9.15: Inkling-2-Mini at 220 tok/s (298 with DSpark) and 14K tok/s prompts on one RTX PRO 6000 | 1 |
| [tm/Inkling-2-Mini#32](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/32) | D | A potential competitor to Qwen4 27B | 7 |
| [tm/Inkling-2-Mini#31](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/31) | D | tuff | 2 |
| [tm/Inkling-2-Mini#30](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/30) | D | Bare-metal C++20/CUDA ingestion of Inkling-2-Mini on a single RTX 5090 | 1 |
| [tm/Inkling-2-Mini#29](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/29) | D | Running Inkling 2 Mini on an Intel Arc Pro B70 (vLLM plugin, DSpark, ~57/76 tok/s) | 16 |
| [tm/Inkling-2-Mini#28](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/28) | D | How to run Inkling 2 Mini on a Mac: up to 128.8 tok/s on an M5 Max with MTPLX 2.13 (24 GB Macs and up) | 2 |
| [tm/Inkling-2-Mini#27](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/27) | D | Inkling-2-Mini on one RX 7900 XTX: 130 tok/s with its draft head (llama.cpp: 25), 2,148 tok/s prompt, and a 52 | 1 |
| [tm/Inkling-2-Mini#26](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/26) | D | Running Inkling 2 Mini on RTX 3090s (1 or 2 GPUs): vLLM recipe, 262K context, ~300 tok/s | 3 |
| [tm/Inkling-2-Mini#25](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/25) | D | chef's kiss | 2 |
| [tm/Inkling-2-Mini#24](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/24) | D | Multi-GPU llama.cpp benchmarks — 2× RTX 5060 Ti 16GB: pp/tg ladder, max context up to 393k, parallel tests up  | 1 |
| [tm/Inkling-2-Mini#23](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/23) | D | Pls release cheap mech interp tools to monitor this model | 1 |
| [tm/Inkling-2-Mini#22](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/22) | D | Basically just Qwen if they knew how to avoid MoE collapse | 3 |
| [tm/Inkling-2-Mini#21](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/21) | D | Tool calling: model plans an ask_user call, writes a lead-in sentence, then ends its turn without the call | 2 |
| [tm/Inkling-2-Mini#20](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/20) | D | vLLM Inkling-2-Mini NVFP4 on a single RTX 3090 (24 GB): working port, 128k context, DSpark | 4 |
| [tm/Inkling-2-Mini#19](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/19) | D | Review in real world tasks? | 7 |
| [tm/Inkling-2-Mini#18](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/18) | D | CMF build for cortiq: Inkling-2-Mini on CUDA, Vulkan, Metal and CPU (one 14.7 GB file) | 1 |
| [tm/Inkling-2-Mini#17](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/17) | D | GLM-5.3 Flash vs Unsloth UD-Q2_K_XL: Japanese house floating in clouds three.js | 1 |
| [tm/Inkling-2-Mini#16](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/16) | D | reddit user reporting 'over-writing' (as opposed to over-thinking) Bash commands and I'm experiencing the same | 4 |
| [tm/Inkling-2-Mini#15](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/15) | D | Dinosaur problem | 14 |
| [tm/Inkling-2-Mini#14](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/14) | D | Surprisingly capable model for its size.  A few problems. | 1 |
| [tm/Inkling-2-Mini#13](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/13) | D | Q8 is unable to run in last updated LM Studio with muttiple gr.cards: CUDA0 error | 1 |
| [tm/Inkling-2-Mini#12](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/12) | D | What Language | 3 |
| [tm/Inkling-2-Mini#11](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/11) | D | MLX builds for Apple Silicon (with DSpark), 16–24 GB Macs included | 2 |
| [tm/Inkling-2-Mini#10](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/10) | D | This model is not available in your region😡😡😡😡😡😡😡😡😡😡😡 | 4 |
| [tm/Inkling-2-Mini#9](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/9) | D | sm_120 support for dflash/speculative decoding | 4 |
| [tm/Inkling-2-Mini#8](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/8) | D | Ideal Sampling parameters please | 3 |
| [tm/Inkling-2-Mini#7](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/7) | D | stuck repeating "actually let me act" | 8 |
| [tm/Inkling-2-Mini#6](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/6) | D | Installation Video and Testing - Step by Step | 1 |
| [tm/Inkling-2-Mini#5](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/5) | D | Thank you! | 3 |
| [tm/Inkling-2-Mini#4](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/4) | D | vLLM W4A16? | 12 |
| [tm/Inkling-2-Mini#3](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/3) | D | Friends, I think we can agree that this one is in the bag! | 1 |
| [tm/Inkling-2-Mini#2](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/2) | D | nvfp4 | 3 |
| [tm/Inkling-2-Mini#1](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/1) | PR | Declare the dtype at the top level of config.json | 1 |
| [tm/Inkling-2-Small#22](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/22) | D | Preserved in the OpenFace archive | 1 |
| [tm/Inkling-2-Small#21](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/21) | PR | Add Vals Index evaluation results | 1 |
| [tm/Inkling-2-Small#20](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/20) | PR | Add DeepCVE public benchmark results | 1 |
| [tm/Inkling-2-Small#19](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/19) | D | This model is very good | 1 |
| [tm/Inkling-2-Small#18](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/18) | PR | Add community evaluation results for Physical-Engineering’s Last Exam | 1 |
| [tm/Inkling-2-Small#17](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/17) | PR | Add community evaluation results for Long-Horizon Terminal-Bench (LHTB) | 1 |
| [tm/Inkling-2-Small#16](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/16) | D | Smaller size (not mini) | 4 |
| [tm/Inkling-2-Small#15](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/15) | D | Open-source NVFP4/MXFP8 expert kernels for Inkling 2 Small on 8x B300, batch invariant | 1 |
| [tm/Inkling-2-Small#14](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/14) | D | Inkling-2-Small vram requirements | 2 |
| [tm/Inkling-2-Small#13](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/13) | PR | Add a generation config | 1 |
| [tm/Inkling-2-Small#12](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/12) | PR | Add generation markers to the chat template | 1 |
| [tm/Inkling-2-Small#11](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/11) | PR | Set the eos and pad tokens | 1 |
| [tm/Inkling-2-Small#10](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/10) | PR | [surge-update] update DAYJOB (Finance) and DAYJOB (Healthcare) for Inkling 2 Small | 1 |
| [tm/Inkling-2-Small#9](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/9) | D | Inkling 2 Small on purpose-built silicon: an open hardware study, and two things we could not find | 2 |
| [tm/Inkling-2-Small#8](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/8) | D | Notes from an independent NVFP4 port of Inkling-2-Small | 7 |
| [tm/Inkling-2-Small#7](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/7) | PR | [marstin-dev] drop sage1.1 for mistral4l on validation set; update tab headline metric | 1 |
| [tm/Inkling-2-Small#6](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/6) | D | is there a way to run it on strata? | 2 |
| [tm/Inkling-2-Small#5](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/5) | PR | Add community evaluation results for Terminal-Bench 2.1, Terminal-Bench, SWE-bench Multilingual, GPQA Diamond, | 2 |
| [tm/Inkling-2-Small#4](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/4) | PR | Add evaluation results | 2 |
| [tm/Inkling-2-Small#3](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/3) | PR | Add minimal quantization config to correct Hub parameter count | 2 |
| [tm/Inkling-2-Small#2](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/2) | D | Hopper cards not currently compatible with the vllm image. | 4 |
| [tm/Inkling-2-Small#1](https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/1) | PR | Adding transformers as the library name | 1 |
| [ggml-org/Inkling-2-Mini#10](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/10) | D | Inkling 2 Mini IQ4_NL on an R9700: 16K setup and results | 1 |
| [ggml-org/Inkling-2-Mini#9](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/9) | D | [resolved] new versions of llama-cli give fast output for more context! (but pelican health..) | 5 |
| [ggml-org/Inkling-2-Mini#8](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/8) | D | NVFP4 vs IQ4 | 1 |
| [ggml-org/Inkling-2-Mini#7](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/7) | PR | Prefer nvfp4 | 1 |
| [ggml-org/Inkling-2-Mini#6](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/6) | PR | nvfp4+q8 | 1 |
| [ggml-org/Inkling-2-Mini#5](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/5) | D | closed | 1 |
| [ggml-org/Inkling-2-Mini#4](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/4) | PR | Clarify BF16 | 1 |
| [ggml-org/Inkling-2-Mini#3](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/3) | D | original repo thinkingmachines Inkling-2-Mini has only 19.5gb model | 19 |
| [ggml-org/Inkling-2-Mini#2](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/2) | D | Installation Video and Testing - Step by Step | 1 |
| [ggml-org/Inkling-2-Mini#1](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/1) | PR | Model card | 1 |
| [unsloth/Inkling-2-Mini#31](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/31) | D | Fine-tune Inkling 2 Mini Locally or for Free! | 1 |
| [unsloth/Inkling-2-Mini#20](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/20) | D | 1.9x Faster Inkling 2 Mini inference + Mainline support + Q8_0 fixes | 12 |
| [unsloth/Inkling-2-Mini#56](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/56) | D | Inkling 2 Mini UD-Q4_K_XL on a single 128 GB Strix Halo: 7/8 offline coding tasks solved in 4.6m median (AMD L | 1 |
| [unsloth/Inkling-2-Mini#55](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/55) | D | UD-Q3_K_XL vs UD-Q4_K_XL on actual tasks | 1 |
| [unsloth/Inkling-2-Mini#54](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/54) | PR | Update dspark/README.md | 1 |
| [unsloth/Inkling-2-Mini#53](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/53) | D | Measured: UD-IQ1_M solves as many real coding tasks as UD-Q8_K_XL (93 vs 92 of 100) | 2 |
| [unsloth/Inkling-2-Mini#52](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/52) | D | RTX 5060 Ti 16 GB - 23+ tok/s with 200k context + vision | 1 |
| [unsloth/Inkling-2-Mini#51](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/51) | D | Intel Arc Pro B60: Inkling 2 Mini running at 60 tok/s with TensorFold and 128K context | 1 |
| [unsloth/Inkling-2-Mini#50](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/50) | D | downgrade of unsloth/llama.cpp? too old model file? | 1 |
| [unsloth/Inkling-2-Mini#49](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/49) | D | prompt test | 1 |
| [unsloth/Inkling-2-Mini#48](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/48) | D | Insanely good | 2 |
| [unsloth/Inkling-2-Mini#47](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/47) | D | [macOS / MacBook Air M4 16GB] Fix for Empty Responses in Ollama & AnythingLLM + Working Modelfile | 1 |
| [unsloth/Inkling-2-Mini#38](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/38) | D | Naked | 1 |
| [unsloth/Inkling-2-Mini#37](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/37) | D | Inkling-2-Mini requires split-buffer support across multiple CUDA GPUs | 3 |
| [unsloth/Inkling-2-Mini#36](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/36) | D | Storage heads-up: 16 GGUF files are stored twice — 135.7 GB of duplicates | 2 |
| [unsloth/Inkling-2-Mini#35](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/35) | D | unsloth/Inkling-2-Mini-GGUF  VRAM Requirements | 2 |
| [unsloth/Inkling-2-Mini#34](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/34) | D | No difference using DSpark? | 2 |
| [unsloth/Inkling-2-Mini#33](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/33) | D | [Fix] Inkling 2 Mini blank output / "!!!" loop on Intel Arc B580 (llama.cpp Vulkan Windows) | 4 |
| [unsloth/Inkling-2-Mini#32](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/32) | D | 128K context uses around 14GB on ROCm, is it normal? | 3 |
| [unsloth/Inkling-2-Mini#30](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/30) | D | Inkling2 mini Q4 K_XL on dual T4 got 27-30 t/s is it expected? | 4 |
| [unsloth/Inkling-2-Mini#29](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/29) | D | Is UD-Q8_K_XL meant to contain no 8-bit tensors? (NVFP4 experts, BF16 elsewhere) | 2 |
| [unsloth/Inkling-2-Mini#28](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/28) | D | Notes from running Inkling 2 Mini as a coding agent on an M5 Max (mainline llama.cpp, DSpark, memory) | 1 |
| [unsloth/Inkling-2-Mini#27](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/27) | D | Intel Arc Pro B70 32GB -> 80 tok/s | 1 |
| [unsloth/Inkling-2-Mini#26](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/26) | D | min_p 0.1 cuts grammar errors 3–6× in non-English text (PL/NL/DE/ES), with no loss in math, tools or agents | 1 |
| [unsloth/Inkling-2-Mini#24](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/24) | D | 8gb VRAM and 32gb RAM feedback - poor perf | 4 |
| [unsloth/Inkling-2-Mini#23](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/23) | D | works of Inkling-2-Mini UD-Q2_K_XL :) | 2 |
| [unsloth/Inkling-2-Mini#22](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/22) | D | Model sometimes endlessly loops on certain prompts (here it was "create a Godot agentic plugin for yourself" | 3 |
| [unsloth/Inkling-2-Mini#21](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/21) | D | Mainline Q2_K_XL not works | 1 |
| [unsloth/Inkling-2-Mini#19](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/19) | D | Mini UD-Q4_K_XL on Apple Silicon (Metal): NVFP4 experts appear to run on CPU, ~10 t/s. Expected? | 2 |
| [unsloth/Inkling-2-Mini#18](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/18) | D | Fix mainline support for DSpark drafter | 3 |
| [unsloth/Inkling-2-Mini#17](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/17) | D | how can i quantize kv cache ? | 5 |
| [unsloth/Inkling-2-Mini#16](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/16) | D | A SYCL-optimized build | 1 |
| [unsloth/Inkling-2-Mini#15](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/15) | D | Unsloth Dynamic 3.1 GGUFs | 3 |
| [unsloth/Inkling-2-Mini#14](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/14) | D | TL;DR: The Out-of-the-Box Experience | 2 |
| [unsloth/Inkling-2-Mini#13](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/13) | D | document button is a 404 | 2 |
| [unsloth/Inkling-2-Mini#12](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/12) | D | Samplling Parameters? | 2 |
| [unsloth/Inkling-2-Mini#11](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/11) | D | it is not made for llama cpp. | 8 |
| [unsloth/Inkling-2-Mini#10](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/10) | D | Dspark - missing confidence head | 3 |
| [unsloth/Inkling-2-Mini#9](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/9) | D | Vulkan blowup with UD-Q8_K_XL | 3 |
| [unsloth/Inkling-2-Mini#8](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/8) | D | EDIT FIXED: Mainline llama.cpp will get gibberish until PR 32704 gets merged | 2 |
| [unsloth/Inkling-2-Mini#7](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/7) | D | Share your model speed here | 18 |
| [unsloth/Inkling-2-Mini#6](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/6) | D | failed to load model | 22 |
| [unsloth/Inkling-2-Mini#5](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/5) | D | nvfp4 | 4 |
| [unsloth/Inkling-2-Mini#4](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/4) | D | Is it qwen 3.8 alternative with MoE? | 8 |
| [unsloth/Inkling-2-Mini#2](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/2) | D | Instructions to run Inkling 2 Mini. | 28 |
| [unsloth/Inkling-2-Mini#1](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/1) | PR | invalid docs url, fixed | 1 |
