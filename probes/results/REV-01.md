# GAP-REV-01 — Full read of docs/research/PLAN_FINAL.md and traceability audit

Status: partial — full read and audit complete; concrete spec corrections listed but **not applied** (task forbids editing existing repo files; spec/13 and PLAN_FINAL untouched)
Date: 2026-12-21
Scope: read all 1,077 lines / 99,470 bytes [M] of `docs/research/PLAN_FINAL.md`; read all `spec/00..13` + `spec/refmath.md`; re-verified spot-checkable claims against repo `refsrc/`, upstream SGLang @ `ffc106df9d1c59cc5e950f26fb728d363344e635`, HF API/HEAD/config/tokenizer/safetensors header for Base, FloatLib manifest, Anneal alpha.md, Goodfire post, and local sysctl. Tags: [M] checked here/today; [S] primary source read; [E] estimate/derived; [unverified] not checked.

## 0. Executive summary

1. **PLAN_FINAL is internally coherent and its spot-checkable claims mostly check out** (SGLang line citations for `uses_k_groups`, controller split rule, MoE act_scale, DSPARK window; FloatLib pins; Anneal alpha.md; mdx platform/varloop lines; 1244-tensor header; config shape facts; Goodfire post content) [S/M].
2. **But the repo's `refsrc/sglang/inkling2.py` is the corrupted concatenated file** that PLAN_FINAL §2 warns about (367 lines of `configs/inkling2.py` + tail of `models/inkling2.py` cut at line 368; 649 lines total vs clean upstream 682 lines). Only that one vendored file differs from upstream; the other 4 `.py` + mdx are byte-identical upstream [M]. This does not break spec/02's citation of lines 194–209 (those are config lines and still intact) but it breaks model-file line numbers and contradicts refsrc/README.
3. **`PLAN_FINAL` §2 errata are not folded into `spec/refmath.md`** (still v1): refmath L23 says router uses 1024-wide K-groups for small batches; refmath L4/§8.2 omits the tokens ≤4096 split rule; §8 item 4 says 1024-wide K-group path "only for small batches" without the `uses_k_groups` conditions. Must apply before kernels.
4. **Cross-reference errors in spec files**: spec/13 GAP-MOD-01 says errata are in §16 (they are in §2; §16 is dispositions); spec/04 line 3 says red-team corrections in §5 (theorems are §5, dispositions §16; errata §2); spec/01 is right (§2).
5. **Over-assertions/unsupported statements in specs**:
   - spec/04 says Anneal "proved by Anneal" / lists Anneal trusted core in TCB before GAP-VER-01/02/03/COM-05 (alpha, macOS build fails per issue title; unverified); should be planned/gated.
   - spec/04 S2 states `R_min = 1023 + C + k` as proved; PLAN_FINAL says candidate R_min and "Lean settles the exact form"; spec/02 says rings `(1024 + chunk + spec depth)`; reconcile (off-by-one + not yet proved).
   - spec/04 D6 collapses θ_qk/θ_rel and drops value-norm/τ bounds; D1 drops r_n>0; D4 drops x′≠0 precondition; D4 shares sum only if x′ ≠ 0.
   - spec/04 §Floating point scalar instances (ℝ, Float64, Bits, Interval) differ from PLAN_FINAL §4.4 (ℝ, Rnd u., Bits, abstract F); align.
   - spec/06 says Goodfire source is "(instruct model)" — post never says this (likely instruct by timeline, inference); correct to "model not stated in post; likely instruct".
   - spec/03 F-LENS says "Reproduces Goodfire figures on Base" — plan says qualitative match only, absolutes not expected, F9 ordering not asserted.
   - spec/01 "Dense storage bf16 (attention, gates, controllers, router, unembed)" omits F32 queries/gate.bias (0.991 MB [M header]); "Exact-mode bf16 decode ceiling" mislabels C-mode mixed NVFP4/MXFP8 expert storage; "~74 tok/s" is [E] arithmetic not measured.
   - PLAN_FINAL line 459 says F32 query/controller etc "~0.5 MB total" — header shows ~0.97 MB for attn/mlp/cross-pass queries + gate.bias (0.991 MB total F32 including tiny expert amax scalars) [M]. Correct ~1 MB.
   - PLAN_FINAL §8.8 Data row presents GF settings `FineWeb sample-10BT, 1–2 shards`, `first 33 tokens after BOS`, `400 docs / 13,233 tokens` as GF facts; post says only "400 FineWeb documents / 13,233 tokens" and "1,250 / 23,750 FineWeb documents" for lenses, no subset, no truncation, no BOS, no average-per-doc rule (33.08 tokens/doc derived [M]). 33-token truncation is an assumption (D9), not GF setting.
   - spec/05 line 9 `SME F32/B16F32/F16F32/I8I32 [M sysctl]` — sysctl on this Mac confirms FEAT_SME, SME2, BF16, I8MM, SME_F64F64, SME_I16I64; does not expose F32/B16F32/F16F32/I8I32 keys [M]; label source/CPU capability properly or mark unverified.
   - spec/08/13 cite arXiv 2603.06728, 2606.17090, 2606.22283 and maderix 5–9% utilisation, macmon notes, applegpu G16, SMEPilot without opening; tag [search-summary]/[unverified] until read.
   - spec/12 line 39 "Heavy jobs ... at most 2 at once on 64 GB" is a proposal, not measured (GAP-INF-03 open); tag [E].
6. **Verified facts** (see matrix): model shape/quantisation config, 1244 tensors, 19.53 GB file, exact header-derived per-token bytes (2.72 GB dense + 1.84 GB experts + 0.92 GB unembed), 512K Base context, eos/pad/temperature/no chat template, loops/slots, visit counts 48/40/8, MoE/top-8/softcaps, Goodfire figure facts/settings, SGLang citations, §16 checked items, spec/13 counts 71 (P0 28/P1 30/P2 10/P3 3).

## 1. Artifact facts verified today [M/S]

### 1.1 HF Base checkpoint (HF API + HEAD range)
- `thinkingmachines/Inkling-2-Mini-Base`, commit `b733a3f3232b24bf3f8015d80ca16705d972d40a` (lastModified 2026-12-11), gated=false, 12 files [M HF API].
- `model-00001-of-00001.safetensors` = 19,526,019,168 bytes; safetensors header 148,408 bytes; header keys = 1,245 including `__metadata__` → **1,244 tensors** [M].
- Data bytes sum = 19,525,870,752 (19.5259 GB; model card says ~20 GB) [M]. Byte dtypes: BF16 994, F32 154, F8_E4M3 48, U8 48 [M].
- Expert dtypes: layers 0–19 `w13_weight` = U8 [128,2304,1152], `w2_weight` = U8; layers 20–23 = F8_E4M3 [128,2304,2304] / [128,2304,1152]; hf_quant_config groups: 74 F32, 993 BF16, 40 NVFP4 tensors config (weight_block_shape etc), 8 MXFP8 tensors config, 1 unembed BF16; required_activation_quantization present for NVFP4/MXFP8 [M].
- Per-layer non-expert weight bytes (header sum): layer 0 = 54.48 MB; layer 5 (global) = 54.78 MB; layer 6 (core + controllers) = 59.20 MB; layer 17 = 59.50 MB; layers 18/23 = 54.48/54.78 MB [M]. Per-expert NVFP4 layer = 4.479 MB; MXFP8 layer = 8.211 MB [M]. This reproduces PLAN_FINAL/spec/01 table (2.72 GB dense, 1.84 GB experts, 0.92 GB unembed; L*≈175K) [M-derived; times still E].
- F32 tensors [M]: 23 `attn_queries.*`, 24 `mlp_queries.*`, 1 `output_query`, 2 cross-pass query tensors [24,2304] each, 24 `mlp.gate.bias` [128], 20×4 expert amax/denominator scalars. F32 query+bias bytes ≈ 0.971 MB; total F32 = 0.991 MB [M]. PLAN_FINAL line 459 "~0.5 MB total" is wrong by ~2×; spec/01 "Dense storage bf16" omits these F32 tensors.
- Base config.json [M]: hidden 2304; 24 layers; vocab 201024/unpadded 200058; 24 q / 8 kv / head_dim 128; d_rel 16; rel_extent 1024; sliding_window_size 1024; local_layer_ids = all except 5,11,17,23 (20 layers); sconv_kernel_size 4; qk_l2_clip 22.627416997969522 (=16√2); rel_l2_clip 8.0; n_layers_per_attn_res_block 6; attn_res_normalize_values true; 128 experts top-8; intermediate 1152; softcaps 4/25; route_scale 8; use_gate_bias true; final softcap 30; log_scaling_floor 8192; alpha 0.1; eps 1e-6; loop core 6–18, num_passes 3, gate_rank 64, is_varloop false; vision 23 layers; dtype bfloat16; model_max_length **524288 (512K)**; quantization modelopt NVFP4 top-level.
- Instruct config [M]: same text shape; model_max_length 1048576 (1M); eos 200006; `mtp_config` present (3 layers, hidden 2304, block_size 8, markov_rank 256, markov_head_type rnn_hidden, target_layer_ids [5,23,41,48]); Base has no mtp_config. **Base context is 512K, not 1M** [S HF Base README/config]; spec/05 grid max 512K is consistent.
- Base `generation_config.json` [M]: do_sample true, temperature 1.0, eos_token_id 199999, pad_token_id 199998. `tokenizer_config.json` has no chat_template, no bos_token; special_tokens_map eos `<|endoftext|>`, pad `<|unused|>`, 14 additional special tokens [M]. Confirms spec/01 special row and spec/10 default temp 1.0; BOS behaviour still open (GAP-MOD-04).
- Base README [S]: "Inkling 2 Mini Base", release 2026-12-11, Apache-2.0, 26.4B total / 5.4B active (3.4B one pass + ~1.0B per extra pass), mixed NVFP4/MXFP8 ~20 GB, trained with context up to 512K, base model (not instruction/chat); hardware list for Base says DGX Spark/GPUs, not Apple silicon (Instruct card lists Apple silicon 32 GB+).

### 1.2 Local machine (sysctl, light checks) [M]
- macOS 26.5.2 build 25F84, Mac16,6, Apple M4 Max, memsize 68,719,476,736 (64 GiB), pagesize 16,384, cachelinesize 128, perflevel0 12 P / perflevel1 4 E, P L2 16,777,216, E L2 4,194,304, P L1d 131,072, iogpu.wired_limit_mb 0.
- CPU features present: FEAT_SME=1, SME2=1, BF16=1, I8MM=1, SME_F64F64=1, SME_I16I64=1; FEAT_SME_F16F16=0, FEAT_SME_B16B16=0, FEAT_SVE_B16B16=0. No sysctl keys for the spec's "F32/B16F32/F16F32/I8I32" labels were found; see correction list.
- PrivateFrameworks listing confirms AppleNeuralEngine, ANECompiler, ANEServices, ANEClientSignals, Espresso, MilAneflow, AGXGPURawCounter, IOGPU (and others); matches spec/08 partially (full list not re-enumerated) [M].

### 1.3 Upstream SGLang @ ffc106df vs repo refsrc [M]
- `refsrc/sglang/inkling2.py` (649 lines) is **not** the clean upstream `python/sglang/srt/models/inkling2.py` (682 lines). Local lines 1–367 are `configs/inkling2.py`; line 368 starts mid-token `um_passes):` and continues a truncated tail of the model file — exactly the "config and model files concatenated and cut at line 368" corruption warned about in PLAN_FINAL §2 / refmath line 5. Local still contains `cache_layer_id`/`conv_layer_id` at lines 194–209 (config part intact), which is why spec/02:27 citation matches; local window rule is at lines 507–509, whereas upstream model file has it at 540–542 (PLAN_FINAL:10 cites 542 correctly for upstream).
- Other vendored files are byte-identical to upstream: `inkling2_attn.py` (627), `inkling2_loop.py` (68; models/inkling_common), `inkling2_moe.py` (1244), `dspark.py` (1040), `Inkling-2-Mini.mdx` (125) [M diff].
- Upstream citations verified [S]:
  - `models/inkling2.py:540-542` returns window if DSPARK else window−1 [S].
  - `kernels/ops/gemm/inkling2_linear.py:234-250`: `uses_k_groups` requires `x.is_cuda`, capability major ∈ (9,10), bf16 dtype, contiguous stride-1, weight.shape[1] ≥ 2560, out features not in (1,2,4) (plus ROCm partials exception) [S]. PLAN_FINAL's citation conditions match. Router K=2304 <2560 and N=128 → no k-groups; wq/wk/wv/gate K=2304 <2560 → plain cuBLAS [E/S from code].
  - `kernels/ops/elementwise/inkling2_loop.py:220` `split = tokens <= 4096`; `:227` `partial_groups = groups if split else 1`; `groups = cdiv(k,1024)` [S]. Matches PLAN_FINAL §2 erratum; refmath line 75 missing the ≤4096 condition.
  - `models/inkling_common/inkling2_moe.py:406` `act_scale = 6.0*448.0/(4.0*25.0*route_scale)` [S].
  - `configs/inkling2.py:118-123` `configure_loop` raises unless `loop_config.is_varloop` true; `_check_num_passes` min 2 passes when not varloop [S]. Confirms refmath line 24 share-cache disabled for Base; SGLang mdx:89 varloop numbers apply only to varloop research checkpoint.
  - `Inkling-2-Mini.mdx` lines 14–17 platform list (B200/GB200, H200, RTX PRO 6000, RTX 5090; no H100), line 89 varloop gsm8k 84.0% 1 pass vs 88.5% 3 pass, shared KV 90.0%, line 93 data-center TP4/EP4, line 109 RTX PRO 6000/5090/DGX Spark TP1/EP1 [S].
- FloatLib manifest verified [S gh raw 2026-12-21]: `lean-toolchain` `leanprover/lean4:v4.37.0`; mathlib rev `b19a33db3379b26e9dd8e640ee93c4f0548fca0a`, inputRev `v4.37.0`.
- Anneal `docs/alpha.md` (raw @ 694bbfac) [S]: Profile v1 refuses place projections (fields, indexing, dereferencing), floats, structs/slices/refs; matches PLAN_FINAL line 12 / #14. x86_64-only target / VM receipt not verified here (GAP-VER-01).
- Goodfire post [S]: fetched and extracted 27,151 chars (including appendix/footnotes); see GF.md. GF post model not explicitly instruct/base; 400 FineWeb docs/13,233 tokens; 1,250 eval docs; 23,750 tuned-lens train docs; no truncation/BOS statement. PLAN_FINAL/spec/13 "~32K chars" is approximate (actual extracted ~27K; HTML 298 KB).

## 2. Traceability matrix (spec files → status)

Legend: ✓ verified [S]/[M]; ◐ partially verified/derived [M-derived]/[E]; ○ [E]/unverified/proposal/open.

### spec/00-principles.md
| Claim | Verdict |
|---|---|
| Exactness ladder definitions L0–L4, rules (exact default, FAST opt-in, research exact, CUDA gap measured) | ✓ coherent with PLAN_FINAL §1/§5; internal specification, no external fact [S] |
| Readability laws (one op/file, twin kernel, crate DAG, data from Lean, number tags) | ✓ matches PLAN_FINAL §0/§3/§10 [S] |
| "Every number in docs carries tag [M]/[S]/[E]" | ◐ violated in places: see corrections (spec/04,05,08,12 untagged/over-tagged) |

### spec/01-model.md
| Claim | Verdict |
|---|---|
| Source SGLang #51926 @ ffc106df | ✓ upstream exists, commit raw fetched [S] |
| Errata tracked in PLAN_FINAL §2 | ✓ correct (§2 has refmath errata); spec/13 says §16 wrongly |
| 26.4B total, 3.4B single pass, 5.4B 3 passes | ✓ [S] Base README/model card (not derivable by simple header param count because NVFP4 packed) |
| 24 layers; 6..17 looped 3× → 48 visits; is_varloop false | ✓ config/loop_config [M] |
| Hidden 2304; 24 q/8 kv/head_dim 128; global 5,11,17,23; SWA 1024 | ✓ config [M] |
| d_rel 16, extent 1024, sink, output gate, L2 clip q/k/rel, k/v sconv kernel 4, log-length scaling global | ✓ config + refmath (sink/gate from refmath) [M/S] |
| Attention residuals over 4 blocks of 6 | ✓ config n_layers_per_attn_res_block=6 [M] |
| Keep/gain controllers rank 64 for attn,k,v,mlp; cross-pass queries | ✓ config gate_rank 64 + local loop file/refmath [M/S] |
| MoE 128 experts top-8, sigmoid + bias, route_scale 8, intermediate 1152, gate 4, up 25 | ✓ config [M] |
| Expert storage NVFP4 L0–19, MXFP8 L20–23 | ✓ header/hf_quant [M] |
| Dense storage bf16 (attention, gates, controllers, router, unembed) | ◐ mostly BF16, but F32 queries/`gate.bias`/cross-pass queries omitted (~0.99 MB F32 total) [M]; correction needed |
| Vocab 201024 padded / 200058 real; softcap 30 | ✓ config [M] |
| eos 199999, pad 199998, no chat template (Base) | ✓ generation_config/tokenizer_config [M]; BOS unknown |
| Vision 23-layer ViT | ✓ config vision_config [M] |
| Per-token bytes dense 2.72 GB, experts 1.84 GB, unembed 0.92 GB, global KV 32 KB/token, local rings 0.16 GB | ✓ header-derived [M]: per-layer 54.48/59.2 MB; expert 4.479 MB NVFP4 / 8.211 MB MXFP8; unembed 0.926 GB; KV arithmetic matches refmath |
| "Exact-mode bf16 decode ceiling ≈5.6 GB/token → ~74 tok/s [E]" | ◐ sum 5.64 GB ✓; "bf16" mislabel (experts NVFP4/MXFP8); throughput [E] requires BW/barrier probes |
| KV = weights near ~175K context [E] | ◐ arithmetic ~5.64e9/32768 ≈ 176K [M]; actual L* pending measurements; label [E] ✓ |
| State per sequence global/local/conv/messages | ✓ structure matches refmath/header; conv state dtype assumed bf16 open (GAP-MOD-05) [E] |

### spec/02-modules.md
| Claim | Verdict |
|---|---|
| Crate DAG / module purposes | ✓ internal plan matches PLAN_FINAL §10; no external contradiction |
| 1244 tensors present | ✓ header 1,244 tensors [M] |
| Diff `cache_layer_id/conv_layer_id` at `refsrc/sglang/inkling2.py:194-209` | ✓ lines match in local file [M], but local file is corrupted concat (see above); cite clean config file upstream |
| 19.5 GB single safetensors | ✓ 19.526 GB [M] |
| 40 local rings "(1024 + chunk + spec depth)", 8 global paged caches | ◐ count 40/8 matches T=3; ring formula conflicts with PLAN_FINAL S2 candidate R_min=1023+C+k_max; fix to R_min(C,k_max) |
| Tokenizer parity tests 10K docs | ○ open GAP-MOD-04 |
| Zero-copy mmap `newBufferWithBytesNoCopy`; typestate; watchdog cap | ◐ design; probes/API details unverified (GAP-GPU-11) |
| Lean/Anneal counterparts | ○ Anneal unverified (GAP-VER-01/02/03) |

### spec/03-features.md
| Claim | Verdict |
|---|---|
| Feature list/levels/acceptance | ✓ consistent with plan mostly |
| F-REF X64/C profiles | ✓ matches plan §2 numeric modes |
| F-DEQ/F-MOE/F-ATT/F-FUSE/F-GRAPH etc exact-mode requirements | ✓ match plan; acceptance depends on kernels/probes |
| F-LENS "Reproduces Goodfire figures on Base" | ✗ over-claim vs plan §8.8 (qualitative match, absolutes not expected, F9 ordering not asserted) — correction |
| F-DECOMP D4 + s_ρ per figure | ✓ matches plan; but add x′≠0 condition |
| X-SHARE/X-PASS "Base not trained for it" | ✓ refmath/plan; literature supports lossy/needs training (see SRC-02) |
| F-SPEC distribution exact; F-DRAFT-* | ✓ matches plan; known-answer tests from Lossless Illusion advised (SRC-02) |
| F-PROBE repeatable within 3%; F-THERM 10-min; F-FINGER | ✓ matches plan §9.2; unmeasured |

### spec/04-verification.md
| Claim | Verdict |
|---|---|
| Line 3 "red-team corrections: PLAN_FINAL §5" | ◐ incomplete: §5 theorems, §16 dispositions, §2 errata |
| "proved by Anneal" / Anneal trusted core in TCB | ○ unverified/premature: Anneal alpha, macOS/x86_64 probes open (GAP-VER-01/02, COM-05) |
| S1 visit/slot bijection | ✓ statement matches plan; agree with SGLang at T=3 config verified [M]; proof open |
| S2 ring ≥ 1023+C+k proved, tightness | ✗ overstated: PLAN_FINAL calls it candidate `R_min(C,k)` pending Lean; spec/02 says 1024+C+k; mark candidate, reconcile |
| Q1/Q2 | ✓ statements match plan; Q2 checkpoint scan not yet done (GAP-MOD-03); `R16` needs definition |
| A1/A2 | ✓ match plan (A1 absolute-aligned 256-key chunks, sink-seeded left fold) |
| D1: Σ c_n S_n, c_n=π_n r_n, Σπ=1 | ◐ matches but drops "for r_n > 0" precondition |
| D2/D4/D5 | ◐ D4 drops "if x′≠0" precondition for shares sum 1; D5 omits "never bank(p−2)" (implied); add |
| D6 ranges | ✗ under-specified vs plan: θ_qk=22.627… for k/q, θ_rel=8.0 for r; k̂ no τ; q̂ ‖≤θ_qk·τ, r̂ ‖≤θ_rel·τ; value norm² ≤128; τ bounds [1, 1+0.1 ln 64≈1.42]; float closed intervals κ∈[0,2], γ∈[−1,1]; fix |
| R1/R2 | ✓ mostly match; add prefill=decode iff same per-element trees; mention A-MMA row independence/P18 explicitly |
| L2 speculative decoding | ✓ math matches Leviathan/Chen; name collides with ladder level L2; optional rename |
| H1–H5 | ✓ match plan including H3 −0 canonicalisation/Inf guard, H5 snapshots; note H4/H5 depend on state snapshots |
| Scalar instances line 49: ℝ, Float64, Bits, Interval | ✗ mismatch with PLAN_FINAL §4.4 (ℝ, Rnd u, Bits, abstract deterministic F typeclass); align or explain |
| Toolchains pin v4.37.0/b19a33db | ✓ verified [S] |

### spec/05-hwmodel-search.md
| Claim | Verdict |
|---|---|
| Machine model macOS 26.5.2 (25F84), Mac16,6 M4 Max | ✓ sysctl/sw_vers [M] |
| 12 P + 4 E; P L1d 128KB; P L2 16MB per 6 cores; E L2 4MB; 128B lines | ✓ sysctl values [M]; "per 6 cores" cluster inference plausible [M-derived] |
| SME+SME2 (SVL 64B), BF16, I8MM; SME F32/B16F32/F16F32/I8I32 [M sysctl] | ◐ SME/SME2/BF16/I8MM verified; F32/B16F32/F16F32/I8I32 not found as sysctl keys (and FEAT_SME_F16F16=0, B16B16=0) — fix source/label or verify via ISA/probe |
| GPU 40 cores, Metal 4 | ○ not re-measured today; from plan/machine info [S/unverified] |
| Memory 64GB, 546 GB/s [S Apple], 16KB pages | ✓ memory/pages [M]; 546 GB/s not re-fetched [S Apple] |
| iogpu.wired_limit_mb=0 → default ≈75% [E] | ✓ sysctl 0 [M]; 75% remains [E]/open GAP-GPU-12 |
| ANE private frameworks present | ✓ subset confirmed [M] |
| SSD Apple AP1024Z 1TB | ○ not re-checked here [unverified] |
| Probes table / cost model | ✓ matches PLAN_FINAL probes (renamed P-BW etc) and cost model; note plan uses P1..P19/NP1..4 names — mapping harmless but could add alias |
| Line 41 `E[|∪ experts over k+1 tokens|] × 4.48 MB per layer visit` | ◐ ambiguous/wrong unit: 4.48 MB is per (visit, expert) for NVFP4, not per visit (8 experts = 35.8 MB); MXFP8 is 8.211 MB/expert; also assume dedup kernel equal bandwidth — SRC-02 2610.34440 warns per-slot vs dedup bandwidth changes crossover; fix formula and annotate pending P14/SPD-04 |
| Workload grid up to 512K | ✓ Base supports 512K [S config/README] |

### spec/06-interp.md
| Claim | Verdict |
|---|---|
| Site model includes GF quantities | ✓ matches plan §8.1 |
| HookIR primitives | ✓ matches plan §8.2 |
| Overhead tiers | ✓ matches plan §8.3 (targets [E]) |
| Determinism contract key = Mac model + macOS build + Metal compiler + PSO hashes | ◐ plan §8.4 key also has pack hash, metallib hash, GPU driver version, tuned.lock; unify |
| GF source "(instruct model; Base results are new data)" | ✗ GF post does not state model; likely instruct by release timeline (Nov 20 vs Base Dec 11); fix wording |
| GF decomposition formula c_w current/prev, +c_ρ measured | ✓ matches post/plan (add s_w = c_w·x′/‖x′‖², c_ρ rounding, x′≠0; GF post omits c_ρ/rounding) |
| "layers write to themselves / read from future layers" | ✓ post; GF layer indexing 1–24 needs explicit mapping note (plan has it; spec/06 not) |
| Lenses logit/tuned/coda per visit/pass | ✓ plan; GF also plots Jacobian lens in Fig 9 while footnoting metrics not suitable/future work; note optional J-lens ambiguity |
| Missing GF settings/reproducibles | ◐ spec/06 doesn't state 104 readers, 56/48 split, 3,490 pairs, 147,456 neurons, 32.4/46% d2027, 13,233 tokens/400 docs, 1,250/23,750 lens docs; add reference to GF.md/R-GF cards |
| Extensions list | ✓ matches plan §8.9 (E1–E19) |

### spec/07-bench.md
| Claim | Verdict |
|---|---|
| Baselines B0–B3 | ✓ matches plan |
| Accuracy/speed metrics and rules | ✓ matches plan §9.2/§5.4; n≥5 etc |
| "llama.cpp and MLX ports" B2 | ◐ MLX PR #2086 open/unmerged per plan [unverified today; GAP-MOD-07 open]; note transformers 5.24 community mention in GAP-COM-02 only; don't assert Base works |

### spec/08-apple-private.md
| Claim | Verdict |
|---|---|
| Private framework names present [M] | ✓ subset confirmed (AppleNeuralEngine, ANECompiler, ANEServices, ANEClientSignals, Espresso, MilAneflow, AGXGPURawCounter, IOGPU; others not re-enumerated) |
| Prior work/arXiv IDs 2603.06728, 2606.17090, 2606.22283 | ○ [unverified] not opened in this audit; mark [search-summary] |
| "fp16 only numerics", "5–9% utilisation in maderix wiki" | ○ [unverified]/search-summary; spec/13 ANE-03 says "reportedly"; label accordingly |
| PV-IOREPORT "some channels broke on newer macOS [S macmon notes]" | ○ [search-summary] unverified |
| PV-AGX-ISA G13 applegpu / G16 undocumented | ○ [search-summary] unverified |
| PV-SME "SMEPilot (arXiv)" no ID | ○ add identifier or mark unverified |
| Ground rules/no SIP/sudo | ✓ good |

### spec/09-agent-prompts.md, spec/10-behaviour.md
| Claim | Verdict |
|---|---|
| Prompts/rules | ✓ consistent with plan; no external facts |
| Default temperature 1.0 as generation_config | ✓ [M] Base generation_config temp 1.0, do_sample true |
| CLI commands/manifest/fingerprint/errors/API | ✓ internal design; no contradiction |
| "Base model, no chat template" | ✓ tokenizer_config has no chat_template [M] |

### spec/11-parallel-build.md, spec/12-swarm.md
| Claim | Verdict |
|---|---|
| Design levels/contracts/tracks/DAG/packet card/branch rules | ✓ matches plan §10–11; C-* contracts align |
| C-VEC contract listed in spec/11 and BOARD, but `packets/C-VEC.md` missing | ◐ repo hygiene finding (not a spec claim) |
| Concurrency: GPU lease 1 benchmark; memory lease at most 2 heavy jobs on 64GB | ○ proposal not measured; GAP-INF-03 open; tag [E] |
| Wave plan/merge gate/claim protocol | ✓ internal design consistent |

### spec/13-research-gaps.md
| Claim | Verdict |
|---|---|
| Counts: 71 gaps, P0 28 / P1 30 / P2 10 / P3 3; all status open | ✓ script count matches [M] |
| GAP-MOD-01 "red-team errata listed in PLAN_FINAL §16, not folded in" | ✗ section wrong: errata in §2; §16 dispositions; also confirmed not folded into spec/refmath.md |
| GAP-GF-01 "~32K chars" | ◐ extracted post text 27,151 chars (HTML 298,235 B); full read done in GF.md |
| GAP-GF-02/03 | ✓ answered/partial in GF.md: no release; model/truncation not stated |
| GAP-SRC-01/02, DAT-02 | ✓ addressed in SRC-01.md, SRC-02.md, DAT-02.md |
| GAP-ANE/GPU etc known numbers | ○ mostly [search-summary]/[E] as tagged; nothing new verified here |
| GAP-COM issue references | ○ titles only as stated; not read in this audit |

### spec/refmath.md (v1; errata not folded)
| Claim | Verdict |
|---|---|
| Header source ffc106df; warning about corrupted sgl/inkling2.py | ✓ warning true; **repo refsrc/sglang/inkling2.py itself is that corrupted concat** [M] |
| §0 constants / config | ✓ matches HF Base config [M] |
| Visit/KV/conv mapping line 24, §5 | ✓ matches upstream config `cache_layer_id/conv_layer_id` + configure_loop varloop guard [S] |
| L4 line 75 controller down "K split 1024 groups summed in order" | ✗ missing tokens≤4096 rule: for tokens >4096 `partial_groups=1` [S inkling2_loop.py:220,227]; refmath still v1; fix in v1.1 |
| L23 line 148 router K-groups "For small batches computed as 1024-wide K-group partials" | ✗ false for SGLang: router K=2304 <2560 so `uses_k_groups` false; wq/wk/wv/gate K=2304 also plain cuBLAS; SGLang trees batch/arch dependent; 1024-group tree is C-mode choice [S inkling2_linear.py:234-250]. Fix L23 and note Q1/Q2 etc |
| §8.2 line 264 "1024-wide K-group path used only for small batches (uses_k_groups:234-244)" | ◐ conditions incomplete (capability major 9/10, bf16, K≥2560, N∉{1,2,4}) and line range; fold errata |
| L10/L13, τ formula, clip thresholds, softcap, routing, experts NVFP4/MXFP8 details | ◐ spot-checked against config/header and plan; not line-by-line audited (GAP-MOD-01 remains open by definition; requires full kernel reading) |
| §9 unknowns flags | ✓ good list; add GF evidence? no |

## 3. Concrete corrections needed in spec/ files (ordered by priority)

1. **spec/refmath.md** (v1.1 errata, before kernels):
   - Line 75: add `split = tokens <= 4096`: for tokens >4096 only one group partial (`partial_groups=1`); the 1024-group summed tree is our C-mode choice, not SGLang parity at large prefill. Cite upstream `kernels/ops/elementwise/inkling2_loop.py:220,227`.
   - Line 148 (L23): remove claim router uses 1024-wide K-groups in SGLang; state router K=2304, N=128 → `uses_k_groups` false (needs K≥2560, bf16, capability major 9/10, N∉{1,2,4}); wq/wk/wv/gate also plain cuBLAS. State C-mode canonical 1024-wide GEMV tree (`K=2304 = 2×1024+256`; `K=4608 = 4×1024+512`) as C-mode choice per PLAN_FINAL §2/§6.5.
   - Line 264 (§8.2 item 4): replace "used only for small batches (uses_k_groups, inkling2_linear.py:234-244)" with full conditions/citation `:234-250`; note SGLang trees batch/arch-dependent.
   - Line 30: mention `Inkling2LoopForConditionalGeneration` is Base architecture (class is same name; not a bug, minor).
   - Line 5: add that repo `refsrc/sglang/inkling2.py` is currently the corrupted concatenation and must be replaced (or cite clean upstream only).
2. **spec/01-model.md**:
   - Line 21 "Dense storage bf16 ..." → "Dense weights bf16 except F32 attn_res/mlp/cross-pass queries and gate.bias (~0.99 MB total; 154 F32 tensors); see header." [M]
   - Line 36 "Exact-mode bf16 decode" → "C-mode decode (bf16 dense/unembed + NVFP4/MXFP8 experts)" [M]; keep [E] on tok/s.
   - Add Base context 512K (`model_max_length=524288`, HF README) vs instruct 1M.
   - Line 4/other refs: keep §2 errata reference; fix spec/13 §16 to §2.
3. **spec/02-modules.md**:
   - Line 27: cite clean upstream config path/lines (or note local `refsrc/sglang/inkling2.py` is corrupted concat; config lines 194–209 happen to be intact) and replace refsrc copy.
   - Line 71: replace "(1024 + chunk + spec depth)" with "R_min(C, k_max) per S2 candidate (1023 + C + k_max; 1024 when C=1,k=0)" pending proof.
   - Line 25: keep 1244 verified; optionally add header fact (19,526,019,168 B, dtypes).
4. **spec/03-features.md**:
   - Line 59 F-LENS acceptance → "Qualitative match on Base F4/F7/F8; F9 reported without asserted ordering; absolutes not expected (PLAN_FINAL §8.8); noise floor applied."
   - Line 60 F-DECOMP: add `x′≠0` condition to shares sum 1 (or refer D4).
5. **spec/04-verification.md**:
   - Line 3: cite PLAN_FINAL §5 (theorems), §2 (errata), §16 (dispositions).
   - Lines 10/13: change "proved by Anneal"/"Anneal trusted core" to "planned Anneal receipts gated on M1 spike GAP-VER-01/02; fallback Verus/Kani or exhaustive aarch64 checks".
   - Line 20 S2: state candidate `R_min(C,k)` as in PLAN_FINAL (Lean settles; C=1,k=0→1024); do not call it proved/off-by-one until settled.
   - Line 32 D1: add "for r_n > 0".
   - Line 34 D4: add "if x′ ≠ 0"; share formula.
   - Line 36 D6: restore θ_qk=22.627… vs θ_rel=8.0, k̂ no τ, q̂/r̂ τ on global, v̂²≤128, τ range, closed float intervals [0,2]/[−1,1].
   - Line 40 R2: add prefill=decode iff same per-element trees; mention A-MMA/P18.
   - Line 49: align scalar instances with PLAN_FINAL §4.4 (ℝ, Rnd u, Bits, abstract F) or explicitly explain Float64/Interval additions.
   - Line 43: consider renaming speculation theorem (e.g. Spec-L2) to avoid ladder-level collision; optional.
6. **spec/05-hwmodel-search.md**:
   - Line 9: cite SME features accurately: sysctl confirms SME/SME2/BF16/I8MM/SME_F64F64/SME_I16I64; mark F32/B16F32/F16F32/I8I32 as ISA/spec expectation / probe target [E/unverified] until verified (FEAT_SME_F16F16=0, B16B16=0 on this Mac).
   - Line 14 SSD model/1TB: tag source or [unverified].
   - Line 41: fix `4.48 MB per layer visit` → `4.48 MB per (NVFP4 visit, expert)` (8 experts/visit = 35.8 MB) and `8.21 MB per (MXFP8 visit, expert)` (65.7 MB/visit for 8); note per-slot vs dedup kernel bandwidth caveat (SRC-02 2610.34440) and pending P14/SPD-04.
   - Add probe alias mapping/table for PLAN_FINAL P1..P19, NP1..4 if keeping different probe IDs.
7. **spec/06-interp.md**:
   - Line 22 contract key: include pack hash, metallib hash, GPU driver version, tuned.lock per PLAN_FINAL §8.4.
   - Line 26: change "(instruct model; Base results are new data)" → "Goodfire model variant not stated in post; released 'Inkling 2 Mini' (likely instruct; Base released later 2026-12-11); Base results are new data."
   - Add layer indexing rule (GF layer N = L(N−1), GF loop t = pass p=t−1) and reference GF settings (GF.md): 400 FineWeb docs/13,233 tokens; 104 readers (56+48); 3,490 pairs threshold |cos|≥0.30; d2027 (+32.4, 46%, contributions 17/19/11/6%, top5 60/62/32/30); lenses 1,250 eval/23,750 train docs; truncation/BOS unstated.
   - Line 27-29: add s_w formula and c_ρ/s_ρ; note GF post omits rounding residual; add footnote that GF Fig 9 plots Jacobian lens while text/footnote defers J-lens metrics.
8. **spec/08-apple-private.md**:
   - Tag arXiv 2603.06728 / 2606.17090 / 2606.22283, maderix 5–9%, macmon notes, applegpu G16, SMEPilot with actual IDs/links or [search-summary]/[unverified]; do not state as [S] until read.
9. **spec/12-swarm.md**:
   - Line 39 "at most 2 heavy jobs" mark [E] proposal pending GAP-INF-03; line 40 concurrency rules accordingly.
10. **spec/13-research-gaps.md**:
    - Line 325 GAP-MOD-01: §16 → §2 (and note §16 dispositions); GAP-GF-01 char count ~27K not ~32K; close/annotate gaps with probes/results/{GF,SRC-01,SRC-02,DAT-02,REV-01}.md per task status (not edited here).
    - GAP-GF-03 note model/truncation remain unstated; D9 is our assumption.
    - GAP-GF-01 known now update full post read; GAP-REV-01 full read done.
11. **docs/research/PLAN_FINAL.md** (reference only, not spec; suggestions for errata record):
    - Line 459 "~0.5 MB total" F32 → ~0.97 MB [M header].
    - §8.8 Data row separate "GF stated" from "plan assumption": GF says FineWeb, 400 docs/13,233 tokens, 1,250 eval docs, 23,750 tuned-train docs; sample-10BT/shards/33-token truncation/BOS are D9 plans, not GF settings.
    - §8.8 F5/F6 writer count/cost verified header weights; note GF unspecified dequantisation/dtype for weight vectors.
    - §2 refsrc path line 104: repo refsrc copy is corrupt concatenation; replace.
12. **Repo hygiene**: add missing `packets/C-VEC.md` or remove from BOARD/spec/11 (BOARD lists C-VEC draft, no card file); refsrc README should note corrupted `inkling2.py` and point to clean upstream [M].

## 4. Which spec claims remain [E]/[unverified] (not fixed by this audit)
- All performance targets/times: ~74 tok/s, 102/123 tok/s, ~0.8k tok/s prefill, TTFT ≤80ms, 1.5ms barriers, 365 groups, 5µs barrier, 16 TFLOPS FP16, 480 GB/s achievable, L* values, prefill 512K 21 min, 3-4 tok/s at 512K, megakernel gains, bar group counts, PSO counts/compile times, memory/disk budgets (except headers/bytes), H5 snapshot cost 23KB, capture sizes, U(n) bytes.
- All probe-dependent hardware facts: GPU wired cap, SLC size, watchdog, Metal float behaviour, batch invariance (A-MMA), ANE throughput/numerics/limits, SME2 peak/rounding, IOReport channels, objc2-metal coverage, Metal 4 MPP, mma bf16 native vs emulated, determinism/row independence, GPU memory etc.
- Model correctness unknowns: full refmath line-by-line audit (GAP-MOD-01..09), NVFP4 nibble order/scale semantics, MXFP8 scale replication, conv dtype/index conventions, attention residual kernel details, BOS/tokenizer edge cases, SGLang numerics, Base load in llama.cpp/MLX/transformers, official reference.
- Goodfire inference: model variant instruct/base, truncation/BOS, subsets/shards, writer vector dequantization, exact numeric tables.
- Tooling: Anneal install/Profile v1/v2, FloatLib/TorchLean/VeriTensor builds, Lean/Mathlib build time/disk, proof difficulty, Verus/Kani fallbacks; library existence/versions beyond FloatLib pins.
- Literature: FP4 attention / looped-KV / spec studies beyond the notes in SRC-02; CUDA anchor not run; Applesilicon spec-decode performance on this Mac unknown.
- Competition: GAP-COM-01..06 titles only; community ports/claims (68.8 tok/s etc.) unverified.

## 5. PLAN_FINAL §16 red-team dispositions audit

§16 lists 41 issues (some merged: 9/26/37, 16/29, 19/30; 36 disposition rows) all accepted except #15 partially accepted. Checked items:
- #1 FloatLib pin: verified [S].
- #10 1024 K-groups not SGLang parity / K=4608=4×1024+512: verified [S code]; errata not yet in refmath (correction list).
- #12 DSPARK window rule: verified upstream `models/inkling2.py:542` [S]; local refsrc corrupted copy has 507.
- #13 F32→BF16 claim not applicable; queries stay F32: verified header F32 queries + 0.99 MB [M]; plan text says ~0.5 MB (minor error).
- #14 Anneal Profile v1 refuses projections: verified alpha.md [S]; crate split/no_std smoke still unverified.
- #15 loop local layers: 20 local physical layers (prelude 5 + core 10 + coda 5), 40→20 (2×) correction: verified from config local_layer_ids/global layers [M].
- #7 B≤8 / L1 grid PL1-constrained: internal consistency; PL1 proof open.
- #20 D4 honest wording/B4a promotion: reflected in spec/04 (but D4 x′≠0 precondition dropped; fix).
- #32 P19 watchdog/display; #33 OS drift contract key: design; probes/proofs open; spec/06 contract key shorter (fix).
- #35 L5 evals + mdx:89 varloop reference: verified mdx:89 [S]; Base eval list now in DAT-02.
- #39 SME/Accelerate: P9b probe proposal; SME sysctl verified partly [M].
- #41 disk ledger: internal budget; 325GB free not rechecked [unverified].
- Other dispositions (2–9,11,16–19,21–31,34,36–38,40) are plan-design decisions, no external factual check; no contradictions found in spec files except as listed.

## 6. Commands used (key)

```bash
wc -l docs/research/PLAN_FINAL.md spec/*.md spec/refmath.md   # 1077 lines; 99470 bytes
# HF header via Range request (16 MB), config/tokenizer/generation_config/README, file sizes via ?blobs=true
curl -s 'https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini-Base?blobs=true'
curl -s -L https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/raw/main/config.json
curl -s -L https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/resolve/main/model-00001-of-00001.safetensors -H 'Range: bytes=0-16777215'
# upstream SGLang @ ffc106df files compared with refsrc/sglang/*
# FloatLib lake-manifest.json / lean-toolchain; Anneal docs/alpha.md
# sysctl, sw_vers, ls /System/Library/PrivateFrameworks
```
