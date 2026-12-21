# Mac ports of Inkling-2-Mini: notes (source family: mac-ports)

Written 2026-12-21 by a research subagent. Read-only research; nothing was run on this Mac except curl/gh reads. No benchmarks were run.
Tags: [M] measured here (none in this file), [S] primary source read (link given), [E] estimate (mine), [unverified] someone else's claim that I did not reproduce.
Raw copies of everything read are in /private/tmp/claude-501/s/418748911588/scratchpad/macports/ (scratch, may be wiped).

## 0. Summary

| Port | Engine | Weights used | Supports Base? | Best plain decode reported | Hardware | Tag |
|---|---|---|---|---|---|---|
| mlx-lm PR #2086 (jundot) | Python MLX + 2 custom Metal kernels | official NVFP4/MXFP8 experts as stored; dense bf16 or re-quantized | Yes in practice: pratikgx converted and ran Base with it (0.32.3.dev28+ge2b5bbd3b) | 39.28 tok/s @4k (official weights, kernels on) | M4 Max 40c GPU 128 GB (tj-doomer) | [S][unverified] |
| pratikgx Base MLX 4-bit / 8-bit | mlx-lm PR #2086 | NVFP4 experts kept, dense affine 4/8-bit | **Yes, Base** | 39.39 tok/s @512 (4-bit dense); official weights 31.77 tok/s @512 | M5 Pro 64 GB | [S][unverified] |
| hizkifw Base 3-bit GPTQ | mlx-lm PR #2086 | 3-bit GPTQ experts | **Yes, Base**; gives a Base perplexity number for the original weights | not given | unknown | [S][unverified] |
| alexpospekhov SwiftRuntime (mlx-swift + 43 Metal kernels) | Swift 6 | NVFP4/MXFP8 experts kept; **dense quantized to Q8 g64** | Instruct only (README names Inkling-2-Mini) | 65.7 tok/s "lossless" **with DFlash 2 speculative decoding**; no plain number | M3 Max 48 GB | [S][unverified] |
| alexpospekhov Pure Core AI | Swift + Apple Core AI + 13 fused Metal ops | same as above | Instruct only | 68.8 tok/s **with DFlash 2 spec decode**; ~78 tok/s claimed GPU ceiling | M3 Max 48 GB, macOS 27.3 beta | [S][unverified] |
| MacInfer (macinfer/macinfer) | C++ / Metal 4, own kernels, SSD expert streaming | official NVFP4/MXFP8/BF16, never re-quantized | Instruct only (pulls thinkingmachines/Inkling-2-Mini) | 24.8-25.0 tok/s (6 GB expert cache), 22.2 @2K / 19.0 @31.2K after split attention | M5 Pro 24 GB | [S][unverified] |
| Strata (Niko1221/Strata) + chrispatil patches | C++ / Metal | Strata SQ-20/15/10 re-quantized packs | unknown (packs are of Inkling-2-Mini) | stock 40.80, patched 55.40 tok/s short; 51.32 @10k; +T8-U6 pack ~+80% on v0.2.29 | M3 Max 64 GB | [S][unverified] |
| llama.cpp (Metal) via unsloth GGUF | ggml Metal | UD-Q4_K_XL, Q8_0, Q2_K_XL | Base GGUFs exist (bartowski, AtomicChat, lyraaaa, jan1k NVFP4-GGUF); not checked here | 24.9 tok/s Q8_0 (M5 Pro); ~55 tok/s short w/ DSpark (M5 Max); 16.2 tok/s Q2 via Ollama (M4 Air 16 GB) | various | [S][unverified] |
| oMLX / mlx-community oQ*e | jundot/omlx | NVFP4 experts kept, MXFP8 tail re-quantized to affine 4-bit, dense affine 8-bit | instruct | not stated in cards | — | [S] |
| rapid-mlx Adaptive-Harmonic | rapid-mlx | 4-bit MLX + 4 MB "bridge" adapter, 3 -> 6 passes | instruct; changes the model | 74.2 tok/s at 3 passes on M3 Ultra (claimed) | M3 Ultra | [S][unverified] |

Bar for us on M4 Max (exact/near-exact, no spec decode): the only M4 Max number is tj-doomer's MLX 39.28 tok/s @4k, 36.06 @16k with official weights [S unverified]. Strata on an M3 Max (400 GB/s spec) reaches 55.4 tok/s with re-quantized packs [S unverified]. Every number above 55 tok/s uses either speculative decoding (alexpospekhov) or a lossy pack (Strata T8-U6) [S].

Byte model corroboration: two independent Metal engines say one token reads ~5.4-5.5 GB (MacInfer ADR-069: "about 5.4 GB"; Strata profile: 5.52 GB short, 5.99 GB at 10k) [S]. MacInfer ADR-066: attention weights over 48 visits ~2.6 GB bf16 > experts 1.84 GB. This agrees with spec/01-model.md:36 (5.6 GB/token) and GAP-PERF-03's split (dense 2.72 + experts 1.84 + unembed 0.92). My derivation: per layer-visit dense attn = (q 3072 + k 1024 + v 1024 + r 384 + gate 3072 + o 3072 + sink 24) x 2304 x 2 B ~= 53.7 MB, x48 = 2.58 GB; experts 44 NVFP4 visits x 8 x 4.479 MB + 4 MXFP8 visits x 8 x 8.211 MB = 1.84 GB; unembed 0.93 GB => ~5.5 GB [E]. Note: the computed task text's "~1.7-2 GB/token, crossover ~60K" is wrong; the spec already says 5.6 GB and ~175K, and the sources agree with the spec.

## 1. mlx-lm PR #2086 "Add Inkling 2 Mini model" (read fully)

URL: https://github.com/ml-explore/mlx-lm/pull/2086 . State OPEN at read time; head 7768808e238c294a97ff891087bd8cf5bb71692c (jundot/mlx-lm branch inkling2-mini), 13 commits, +2389 lines. Stacked on #2061 (Inkling 2 Small, also OPEN, draft). [S]
Files read in full: mlx_lm/models/inkling2/{checkpoint.py, config.py, kernels.py, layers.py, model.py}, plus PR body, all 9 comments, PR #2061 body + comments, and diffs of utils.py/generate.py/server.py.

### PR body [S]
- Text + image; tensor parallel works; pipeline parallel refused for looped models ("repeated layers can fall on two stages"); DSpark not included.
- Supported checkpoints listed: only thinkingmachines/Inkling-2-Mini (instruct). Reference implementation: transformers PR #51050.
- M3 Ultra 512 GB: 4k prompt 921.8 / 1516.3 tok/s (kernels off/on), gen 28.84 / 32.07; 16k 766.6 / 1472.3, gen 28.78 / 32.50; peak 26.5/24.3 and 36.5/24.6 GB. Sample run: gen 34.275 tok/s, peak 19.687 GB. [S unverified]

### Technique (code) [S]
- Loop (model.py `_run_loop`): prelude layers 0-5 run once; for pass p>0 the hidden state AND block states are **reset to the prelude output**; a message "bank" = (block_states of the previous pass's core beyond the prelude blocks, unweighted_rms_norm(previous pass final hidden in f32)). Each core layer i gets messages = depth_attention(bank, query[i]) with 4 queries (q,k,v,mlp). Coda runs after pass 3. Matches spec/refmath.md:225 ("Each pass restarts from the prelude stream").
- Caches: `make_cache` builds one CacheList(KV, ArraysCache(4)) per **layer visit** (48), RotatingKVCache(max_size=1024) for sliding layers, KVCache for global. 4 conv states per visit (k, v, post-attn, post-mlp).
- Attention residual (layers.py `DecoderLayer.__call__`): normed_residual = rms(x_f32); boundary layer (idx % 6 == 0) appends normed_residual as a new block and uses attention output alone as residual; others add. Global layers use 3 attention_input queries (q,k,v), local 1. Final: final_input query over block states + rms(hidden) then norm.
- MessageGate: concat(rms(h), rms(m)) -> down(bf16) -> f32 -> forget=tanh(), gain=tanh(); out = (1-forget)*h + gain*m.
- Short conv: local layers static depthwise conv, `(conv + x)/sqrt(K+1)`, conv run in weight dtype; global layers DynamicShortConvolution: static_w + weight_proj(input) per head, `/sqrt(2K+1)`.
- Attention: q ScaledL2Clip (learned scale, thr 22.63), k L2Clip, v unweighted rms norm, rel ScaledL2Clip (thr 8); global layers multiply q and rel by tau = 1 + 0.1*log(max((pos+1)/8192, 1)); bias = rel @ proj (d_rel x extent); sinks = sink_proj(x) per token per head; output * sigmoid(gate_proj(x)) then o_proj.
- Prefill (L>1, bf16): custom Metal `relative_attention` flash kernel: simdgroup 8x8 matmuls with **Q, K, V and P in half** ("q and k are clipped and v has unit RMS, so half holds them"), f32 accumulators, online softmax seeded with the sink logit, bias added for d<R.
- Decode (L==1, B==1): `mx.fast.scaled_dot_product_attention` with an additive mask carrying the relative bias **cast to query dtype (bf16)** and sinks cast to bf16. B>1 decode falls back to an fp32 reference path.
- Depth attention (attn-res / message bank): custom Metal `depth_attention` kernel, f32, simd_sum reductions.
- Router: logits f32; selection by sigmoid + e_score_correction_bias; weights = **unbiased** sigmoid scores renormalized (+1e-20) x route_scale 8; custom `expert_routing` kernel on Metal.
- Experts: SwitchLinear gate_up with interleaved rows (`gate_up[...,0::2]`, `[...,1::2]`); softcapped SwiGLU in f32: tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25. Combine in f32.
- NVFP4 (checkpoint.py): weight viewed as uint32, `_scale` -> scales, global_scale = amax * (6*448) / outer_scale_denominator. MLX's NVFP4 dequant divides global_scale by 2688 (https://raw.githubusercontent.com/ml-explore/mlx/main/mlx/ops.cpp, fallback dequant: `inv_scale_enc = global_scale / (448*6)`), so the effective per-expert factor is amax/denominator, same as MacInfer ADR-066 and spec/refmath.md:173. In MLX's fallback the division is done in out_type (bf16), which rounds the factor [S ops.cpp]; whether the Metal qmm kernel does the same: unknown.
- MXFP8: layers 20-23 loaded as mode "mxfp8" group 32 (utils.py change: fp8 ue8m0 with weight_block_size [1,32] -> mxfp8). Per-layer mixed quant comes from the checkpoint's declared quantization (#2061 comment: "experts now load through load_model, since the public checkpoints declare their quantization").
- Kept in f32: router weight + bias, forget/gain projections, all attn-res/message queries. quant_predicate excludes vision tower and message gates.
- Logits: lm_head -> f32 -> 30*tanh(x/30) -> slice to unpadded 200058.

### Comments [S]
- chrispatil, cybernetlab (M3 Max, M1 32 GB): no tool-call parser; transformers warning about model_type `inkling2_loop`.
- lucasgelfond: perf PR jundot/mlx-lm#4 (CLOSED): stop converting short-conv state bf16->f32->bf16 each step: +2-3% prefill, +1.5-2% decode on M4 32 GB MBP [unverified].
- FezVrasta (M5 Pro 48 GB, AI-written): mlx-community/Inkling-2-Mini-4bit config lacked vision_config.model_type/text_hidden_size -> transformers 5.24 ValueError (4608 vs 2304), fixed Nov 22. 31,187-token prompt: llama.cpp Q8_0 122.0 s TTFT (256 tok/s) vs MLX 4-bit 37.5 s (~830 tok/s); gen 24.9 vs 28.7 tok/s; RSS 30.5 vs 17.4 GB. llama.cpp compute buffer at 64k ctx: 6,646 MiB @ub512, 13,296 @ub1024, 26,604 @ub2048. Prefix cache: only appended turns hit ("looped layers' caches can't be trimmed"). Defaults --max-tokens 512 --temp 0.0 vs generation_config temp 1.0. [unverified]
- anemitz (M5 Max, MLX 0.32.4): commits 0c4c991 vs e2b5bbd bit-identical logits on 505 positions; vs streamed FP32 transformers-based reference: top-1 agreement 497/505, max row abs logit error up to 5.316 (multilingual), medians 0.31-0.97. Checkpoint revision ed40e7da. [unverified]
- **tj-doomer (M4 Max 40-core GPU, 128 GB, MLX 0.32.5, macOS 27.2.1), official Inkling-2-Mini weights**: 4k prompt 610.3/933.4 tok/s (off/on), gen 35.39/39.28; 16k prompt 431.0/714.2, gen 33.65/36.06; peak 25.2/22.9 GB and 35.2/23.2 GB. One 16k run dipped to 26.51 tok/s (thermal/background suspected). [S unverified] -> closest public analogue to our machine.
- mijuny (M1 Ultra under Linux, Vulkan MLX fork): fusing glue into mx.fast.metal_kernel took decode 8.46 -> 18.69 tok/s with identical 48-token hash; primitives/token 14,996 -> 8,756. ~6,200 primitives/token were glue (sconv+state gather, L2 clip, message gate prep/apply, attn gate, MoE combine, SwiGLU slicing). [unverified]
- chrispatil (Strata, M3 Max): barrier groups per token ~925 -> 651; each serial barrier group ~5-7 us on that Mac; fusing K/V conv + Q/R clip INTO split-K attention lost 1.98% at 10k; kept fusions must be bit-exact or pass a logit gate. [unverified]
- jundot: vision_config keys fixed; prefix reuse only for appended turns because short conv states can't be trimmed; #2115 adds tool parser.

### PR #2061 (Inkling 2 Small) [S]
https://github.com/ml-explore/mlx-lm/pull/2061 . "relative_attention is the prefill attention with the relative position bias and the per-token sink, which MLX SDPA does not take." Router stop_gradient fix for LoRA (brendanboyle87). Custom kernels skipped in training mode.

## 2. MLX ports of the BASE checkpoint

### pratikgx/Inkling-2-Mini-Base-MLX-4bit and -8bit [S]
https://huggingface.co/pratikgx/Inkling-2-Mini-Base-MLX-4bit , https://huggingface.co/pratikgx/Inkling-2-Mini-Base-MLX-8bit
- Converted with mlx-lm 0.32.3.dev28+ge2b5bbd3b (PR #2086 build), mlx 0.32.4; mlx_lm.convert leaves NVFP4 experts untouched and re-quantizes 178 other modules to affine 4/8-bit g64. Card says nothing about the MXFP8 tail (config top-level quant nvfp4).
- **Base loads and runs** under PR #2086: "The capital of France is" -> "Paris"; few-shot math 18/20, code 10/10 (after restoring a leading space that the MLX streaming detokenizer drops; raw 1/10), facts 8/8, needle 16K/32K 5/5. Official Base weights in MLX, both conversions and a llama.cpp Q4_K_M GGUF scored the same.
- M5 Pro 64 GB Mac mini, greedy, 256 gen tokens (4-bit dense): 512: 928 prompt / 39.39 gen; 4K 1114 / 38.02; 16K 990 / 35.93; 32K 894 / 32.72; 64K 715 / 27.40; 128K 508 / 20.44 tok/s; MLX peak 18.8-25.0 GB. 8-bit dense: 36.94 @512 ... 19.69 @128K. Official Base weights in MLX: 31.77 tok/s @512; llama.cpp Q4_K_M 34.54. [unverified]
- Base card facts quoted: released 2026-12-11, no chat template, trained up to 512K context.
- Not read: the field note (github.com/pratikgx/local-ai-field-notes) and the bench dataset.

### hizkifw/Inkling-2-Mini-Base-MLX-3bit-GPTQ [S]
https://huggingface.co/hizkifw/Inkling-2-Mini-Base-MLX-3bit-GPTQ
- Requires PR #2086. Held-out 6,144 tokens FineWeb-Edu + WikiText-103: **original Base (NVFP4+MXFP8) NLL 1.9795 nats/tok, PPL 7.24**; 3-bit GPTQ 2.0004 / 7.39. Calibration with 3-pass Hessian accumulation over the looped layers. [unverified] Useful as an external sanity anchor for our ix-ref perplexity, but the exact token set is not published in the card.

## 3. alexpospekhov: Swift 6 / Apple Core AI ports (HF Inkling-2-Mini discussion #98)

Thread: https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/98 (read all 4 comments). Code: https://github.com/alexpospekhov/inkling-2-mini-apple-silicon (README, ARTICLE.md, COMPONENTS.md and the hardware-laws doc fetched; README + ARTICLE read; laws doc only grepped). Weights: alexpospekhov/Inkling-2-Mini-Apple-Silicon-MLX, -CoreAI. Blog https://huggingface.co/blog/alexpospekhov/inkling-2-mini-apple-silicon NOT read.
- Hardware: M3 Max 48 GB, macOS 27.3 beta 2/3. **Instruct only.**
- Technique: experts kept in NVFP4 (0-19) / MXFP8 (20-23); **dense embeddings, attention and output head quantized to symmetric Q8 g64 (KL 0.0027 vs BF16)**; ViT on ANE LUT8. SwiftRuntime = mlx-swift + 43 custom Metal kernels; Pure Core AI = 13 fused TorchMetalKernel ops in Core AI graphs, 18.6 GB AOT weights mmapped clean.
- "68.8 tok/s lossless" = **DFlash 2 tree speculative decoding** (incoai/Inkling-2-Mini-DFlash2 drafter), effort 0.0, averaged over 4 domains (JSON 82.5 ... Russian prose 44.6). Lossless means spec decode preserves the (Q8-dense) target, not bf16. No plain autoregressive tok/s given for their own runtime; upstream mlx-vlm 0.8.2 plain = 21.8 tok/s on the same M3 Max. [S unverified]
- Long context: INT8 symmetric global KV (group-32 fp16 scales) + Quest top-256 pages (64-token pages): 768K at 52.5 tok/s, 32.4 GiB footprint, requires `sudo sysctl iogpu.wired_limit_mb=40960` (we must not do this without approval). Quest is approximate (single passkey test only).
- Measured bandwidth probe M3 Max: 361.0 GB/s median, 375.9 p10 of 400 spec. M4 Max "~495" GB/s is their **projection**, not measured.
- Negative results: post-hoc pass-3 early exit KL 0.82-0.96 (ungated), gated p2_max>=0.99 qualifies 10% of tokens and still 4.2% top-1 disagreement (KL 0.175); 4-bit KV values / Q4 o_proj much worse than Q8; ANE drafter concurrent with GPU cut GPU BW 362 -> 313 GB/s (13.4%). Dynamic top-p MoE (mean 6.24 experts) KL 0.0215.
- Apple bugs filed: apple/coreai-models#586 (shared MTLCommandQueue pins residency, GPU OOM), #587 (per-op MTLTensor alloc 33.5 ms CPU per 50 ms round), #588 (min-deployment 27.0 silently drops MPSGraph specialization: 2.2-3.5x slower and NaN on single-token steps). [unverified]
- nikkikaelar (same thread): Base-like tail argument; varloop repo has identical 1,244-tensor index, 19,525,870,752 bytes and hf_quant_config; mtp_config.target_layer_ids [5,23,41,48] index the 48-visit unroll. [unverified]

## 4. MacInfer (HF discussion #100)

Thread: https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/100 (closed, 1 comment). Code: https://github.com/macinfer/macinfer (Apache-2.0, C++/Metal 4). Read: README, docs/usage.md, docs/design.md (grepped), ADR-066, 067, 069, 075, 079, 080 in full; ADR-068, 070, 072-074, 076-078 fetched but only skimmed via titles.
- Claim: official checkpoint unchanged, Metal kernels decode NVFP4/MXFP8 in registers; experts cached in RAM, rest streamed from SSD; M5 Pro 24 GB: ~25 tok/s, ~19 tok/s at 31K. Text only. Instruct only (pull refuses unknown families; Base not mentioned). macOS 27.2+, M2+.
- Formats (ADR-066) [S]: NVFP4 two E2M1 per byte, **low nibble first**; E4M3 scale per 16 values of a row; per-expert f32 factor amax[e]/outer_scale_denominator applied to the **row sum**, not each weight. MXFP8: E4M3 + E8M0 per 32. Expert sizes 4,478,976 B (NVFP4) / 8,211,456 B (MXFP8); all experts 15.67 GB; other text weights 3.22 GB (embedding and head 0.93 GB each). Metal 4 `matmul2d` (MPP TensorOps) scale planes must be ue8m0 per 32 (static_assert in MPPTensorOpsMatMul2dImpl.h) -> NVFP4 cannot feed matmul2d directly; decode to half first (code x E4M3 scale is exact in half). MXFP8 fits matmul2d as stored. hf_quant_config asks for NVFP4 **activation** quantization with "four over six" rule; MacInfer (and transformers) use 16-bit activations instead.
- Reference (ADR-067): transformers v5.24.1 `inkling2_loop` pinned; CPU reference matches NVFP4/MXFP8 decode bit for bit, layer outputs within 1e-5, small-model logits 7.9e-5.
- GPU decode (ADR-069): activations f32; 49 command buffers per token (CPU picks experts between them); precise exp/tanh; expert sum in id order. Real weights: GPU vs CPU cosine 1-2.1e-12. Best 24.9 tok/s; GPU busy 26 of 40 ms; 14 ms idle = 7.3 ms launches + 2.4 ms CPU wake + 4.2 ms hand-offs. "A token reads about 5.4 GB from RAM"; calibration read 288 GB/s on M5 Pro.
- Split decode attention (ADR-079): original kernel 1 TG per q head = 0.26 us/position, 32 GB/s; split over positions (16 chunks per kv head, all 3 q heads of a kv head in one TG, merge kernel) -> ~264 GB/s (92%); 31.2K decode 8.52 -> 19.02 tok/s, identical token checksums.
- Prompt attention on matrix units (ADR-075): matmul2d with f32 Q,K for scores, half P, f32 V; relative profiles transposed [extent][16]; window layers stage ring rows + pass rows into a linear buffer because "a pass can be longer than the ring. Then its rows overwrite rows that the pass still needs." 64-token prompt vs decode cosine 1-8.0e-4 with half inputs.
- bf16 KV (ADR-080): transformers rounds k (after clip) and v (after norm) to bf16 before cache.update(), so a bf16 cache **is** the reference; f32 cache moves the reference by row error 2.7e-2. 32 KiB/position global. 31.2K decode 19.2 -> 20.9 tok/s. Prompt 131K: 428 tok/s prefill, 14.38 tok/s decode; 262K: 305 / 9.77. 1M ctx needs 32 GiB global KV.

## 5. Strata + chrispatil Metal tuning (mentioned in PR #2086)

https://github.com/Niko1221/Strata (MIT, README + docs/MAC.md grepped), https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning (README head read, ~14 KB of 111 KB).
- Strata Inkling packs: SQ-20 19.37 GB, SQ-15 14.35, SQ-10 10.47 (own re-quantization, not the official NVFP4). Engine `strata-inkling`.
- chrispatil (M3 Max 64 GB, SQ-20, DSpark off, 1 slot): 36 kernel patches 40.80 -> 55.40 tok/s short (+35.8%), 38.13 -> 51.32 @10k, prefill 800 -> 924 tok/s @10k. Profile: 18.07 ms/token, ~5.52 GB read/token (5.99 @10k); unembed ~397 GB/s, dense ~378, experts ~323 GB/s; remaining overhead = 651 serial barrier groups x ~5.6 us + 0.36 ms launch/wake. T8-U6 pack (8-bit trunk + lower-bit unembed) +29% more, lossy. DSpark made temp-1.0 serving slower. [unverified]
- Bugs found: (1) stock Strata Metal **local K/V ring sized to the window only; chunked prefill > 1,024 overwrote rows still needed -> future-token leakage**; fixed by sizing ring = window + chunk (Strata PR #7098, closes #7024, in v0.2.24; +80 MiB/slot). (2) Q8_ROW unembed read at wrong offset (draft PR #7505). (3) Multi-row (M>1) kernels sum in a different order than M=1: only 10/40 answers matched solo greedy runs; fixed by opt-in batch-invariant patches (STRATA_INK_M_INVARIANT=1, upstream PR #7639).

## 6. llama.cpp on Macs (unsloth GGUF discussions)

- unsloth #28 https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/28 (Domizer, M5 Max 128 GB, b12721 Metal, UD-Q4_K_XL, q8_0 KV, FA, 262k ctx): ~55 tok/s short with DSpark (61% accept, draft n-max 2), long answer 47 -> 28 tok/s; wired memory 43 GB @131k, 62 GB @262k, 101 GB @524k = ~146 KB/token on top of ~24 GB. 4 parallel agents slower (prompt 380 -> 110 tok/s/request). DSpark merged in llama.cpp PR #32218 on 24 Nov. [unverified] My check: 8 global visits x 2 x 8 x 128 x ~1.06 B (q8_0) ~= 17 KB/token, so 146 KB/token implies llama.cpp sizes far more than global KV per token (e.g. unbounded caches for SWA visits or per-slot duplication) [E]; root cause unknown.
- unsloth #47 https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/47 (MacBook Air M4 16 GB, Ollama, UD-Q2_K_XL 9.9 GB): empty responses because Ollama template didn't append `<|message_model|>` and `<|end_message|>` as stop cut off after the thinking block; fix: stop on `<|content_model_end_sampling|>`; ~16.2 tok/s at num_ctx 4096. Instruct-only issue (chat template). [unverified]
- llama.cpp Q8_0 on M5 Pro: 24.9 tok/s, 256 tok/s prefill at 31K (FezVrasta, above).

## 7. Other Apple-Silicon artifacts seen (cards only)

- mlx-community/Inkling-2-Mini-4bit https://huggingface.co/mlx-community/Inkling-2-Mini-4bit : experts original (NVFP4 + per-expert global scale; MXFP8 20-23); attention/embed/head affine 4-bit g64; router f32; message gates unquantized. [S]
- mlx-community/Inkling-2-Mini-oQ4e-mtp (oMLX v0.8.1, jundot/omlx): NVFP4 experts kept; **MXFP8 experts of layers 20-23 re-quantized to affine 4-bit**; dense affine 8-bit; DSpark bundled for "Lightning MTP". 4.915 bpw. [S]
- mlx-community/Swift-Inkling-2-Mini-oQ4e: same recipe, oMLX 0.8.5rc1. [S]
- rapid-mlx/Adaptive-Harmonic-Inkling-2-Mini-4bit-MLX: adds 4 MB "bridge" at L17->L18 and runs 3 or 6 passes adaptively (48 -> 84 visits); stock 74.2 tok/s at 3 passes on M3 Ultra; benchmark claims not checked. It modifies the model (not Base). [unverified]
- HF search (https://huggingface.co/api/models?search=Inkling-2-Mini-Base) also lists Base GGUFs (bartowski, AtomicChat, lyraaaa, jan1k NVFP4-GGUF), scasella91 WebGPU, mlboydaisuke LiteRT-LM. Not opened.

## 8. HF Inkling-2-Mini discussion #99 (not a Mac port; read for traps)

https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/99 (alexmv2025, C++/CUDA, RTX 5090). Read the first ~30K of 42K chars.
- Mini: 34.10 tok/s after moving experts into a device slab (first 6.10 tok/s because experts were host-resident and staged per fetch); message_gate_down kernel 416 -> 7 us; router 120 -> 29 us.
- Traps it lists: w13 rows interleaved gate/up (split-in-halves gives PPL 12,881 vs 30.4, "the" instead of "Paris"); per-tensor precision must be read from hf_quant_config / scale siblings, not config.json; router bias for selection only; loop_config only in text_config (24 vs 48 visits); cross-pass queries merged to [12][4][2304] in [q,k,v,mlp] order; attn_res.attn_queries.i belongs to layer i+1; is_varloop is never branched on in transformers 5.24 forward; boundary layer residual = attention output alone; convolve-then-clip order.
- Its claim "Base is pure BF16, no hf_quant_config" is about the original 952B "Inkling", NOT Inkling-2-Mini-Base (whose config.json has quantization_config modelopt NVFP4 [S https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/raw/main/config.json]).
- Its "BOS none / EOS 200006" row is for instruct; **Base config.json eos_token_id = 199999** vs instruct 200006 [S, both config.json diffed].

## 9. Config diff Base vs instruct (both config.json fetched) [S]
Only differences: eos_token_id 199999 (Base) vs 200006; instruct has mtp_config (DSpark 3 layers, target_layer_ids [5,23,41,48]); model_max_length 524288 (Base) vs 1048576. Everything else identical (incl. swa_num_attention_heads 24, swa_num_key_value_heads 8, swa_head_dim 128, quantization_config modelopt NVFP4).

## 10. Traps for ix-* (detailed list is in the structured return; short form)
1. Local ring must hold window + chunk during chunked prefill (Strata #7024). 2. bf16 KV rounding point = after clip/norm, before cache (MacInfer ADR-080). 3. Short-conv states cannot be trimmed: prefix reuse needs conv-state checkpoints. 4. MLX numerics are not an exact oracle (half QK/PV prefill, bf16 bias mask in decode). 5. Streaming detokenizer drops the first leading space (mlx-lm #2093). 6. EOS differs Base vs instruct. 7. Batch invariance across M=1 vs M>1. 8. NVFP4 factor amax/denominator in f32, applied once to the row sum. 9. w13 interleave, attn_queries i+1, cross-pass query merge order, router bias. 10. Barrier/launch overhead dominates the glue: ~650-925 barrier groups at ~5-7 us on M3 Max.

## 11. Not read / limits
- GitHub code search hit an API rate limit (403) once; I used raw file fetches instead.
- Not read: alexpospekhov HF blog post; macinfer ADR-068/070/072-074/076-078 bodies; the remaining ~97K chars of the chrispatil README and its docs/results.md; Strata source; pratikgx field note and bench dataset; rapid-mlx full card; ggml-org GGUF #3/#8/#9; jan1k NVFP4-GGUF; the incoai DFlash2 card. No HF discussion was found that mentions "Strata" apart from PR #2086 comments.
- Nothing measured on this M4 Max ([M] = none).
