# vLLM source family: Inkling issues and PRs (vllm-project/vllm)

Reader: inkling-ix engine builders. Scope: all Inkling-titled issues/PRs in vllm-project/vllm, focus numerics, KV/conv state, prefix caching, spec decode (#70267), DSpark, determinism, kernels.
Date read: 2026-12-21. vLLM main at read time: `8cd19a63a633757e18c60091d4e7573e7bfcfb31` (inkling2 model sources mirrored read-only at
`/private/tmp/claude-501/s/418748911588/scratchpad/vllm/src@8cd19a63a6/inkling2/`; raw issue/PR bodies+comments at `/private/tmp/claude-501/s/418748911588/scratchpad/vllm/<N>.txt`).

Tags: [S] primary source opened (thread or source file); [M] measured here (none: no runs were done); [E] estimate; [unverified] claim made by a thread author that I did not check independently (most numbers in threads are the author's own measurements on NVIDIA/AMD hardware; they are [S] for "X reported Y", [unverified] for Y itself).

Caveat: Inkling (v1, `vllm/models/inkling/`) and Inkling 2 (`vllm/models/inkling2/`) share some code (`InklingConvState`, sconv_swa_attn). Items about Inkling v1 / Inkling-Small are marked v1; v1 has different dims (window 512, 256 experts, MTP not DSpark).

## 0. Search coverage

- `gh search issues --repo vllm-project/vllm inkling --limit 300` -> 105 issues (all returned). `gh search prs ... inkling --limit 300` -> 300 (limit hit; search is full-text so many are non-Inkling noise). Filtered by title regex /inkling|dspark|short.?conv|sconv|varloop|loop/ -> ~50 issues, ~130 PRs.
- Follow-up title-scoped searches (`inkling in:title`, `dspark`, `sconv`, `looped`) failed: GitHub search API rate limit (30/min) hit with HTTP 403 (shared token, other agents). So PRs beyond the 300-hit cap are NOT enumerated. Gap.
- Opened in full (body + all comments via REST): 74 threads listed in section 9. Many others only read by title (frontend/parsers/renderers/recipes; out of scope).

## 1. Determinism / "lossless" spec decode / prefix caching (the big ones)

### #70267 [S] DSpark greedy output differs from no speculation, deterministically (open)
https://github.com/vllm-project/vllm/issues/70267
- Report: H100 NVL TP1, Inkling-2-Mini rev 7a67ae23, PC off on both servers. DSpark k=7 vs no spec: 12/16 text prompts identical (plain), 15/16 (json); differing ones differ identically every repeat; divergence mid-sentence, coherent. Real workload 77-80% identical vs ~91% between two no-spec servers. [unverified numbers]
- Only maintainer-side reply (devanshi-code18, 2026-12-05): default mode does not promise bitwise equality: verify runs 8 tokens/request (7 drafts + 1), target kernels see a different token count and round differently (traced in #70266). Under `VLLM_BATCH_INVARIANT=1` with #70471 or #70529, DSpark == no spec bit for bit on H100 (and B200 with #70529). [S comment; unverified result]
- => Root cause class: M-dependent kernel selection, NOT a DSpark acceptance bug. Spec decode is lossless in distribution, not in bits, unless every kernel is batch/M-invariant.

### #70266 [S] prefix caching changes greedy output of image requests sent one at a time (open)
https://github.com/vllm-project/vllm/issues/70266
- Only requests with a prefix hit diverge; first send of each image matches. hclsys (GB10): not #70246. LPLS1zhang (sm_120): "not image or KV/conv_state corruption; M-dependent kernel dispatch after a prefix hit". Text prompts >=64 tokens with cached=64 give step-0 logprob diff 1.36. hclsys table: cached 64/128/192/320 -> max logprob diff 1.32/1.52/1.25/0.46, cached=0 bit-identical. [unverified numbers]
- List of M-dependent Inkling-2 ops (LPLS1zhang comment): ops/linear.py, ops/ll_gemm_sm120.py, sconv.py dynamic_taps, vision.py _linear, loop.py blend, model.py Inkling2LogitsProcessor._apply_head, dspark.py Inkling2MarkovHead.{context,step}, ops/attn_res.py (_attn_res_row_kernel when num_tokens*num_q<=256 vs _attn_res_kernel), ops/conv_mix.py (SM90/SM100), ops/attention.py plan_attention/plan_decode_attention, ops/attention_sm90.py (BLOCK_N 128 vs 64 at block_m<=32 vs >=64, 3.05e-4 diff at qm<=4 vs >=5).

### #75497 [S] prefill differs from enforce_eager at some prompt lengths (closed)
https://github.com/vllm-project/vllm/issues/75497
- H100: CUDA-graph modes differ from eager only at prompt lengths 25-31 (padded to 32). Root cause traced to ONE matmul: attention output projection `wo_ud` (attention.py:412): cuBLAS rounds a row differently at 25-31 rows than at 32. Confirmed on SM120 by reporter: eager plus a second prompt that reaches the padded count matches default bitwise at all 64 lengths. => row-count (batch) non-invariance, not padding-row leakage. [S comments; unverified results]
- Lesson: "eager" is not a fixed reference either.

### #75723 [S] SM12x low-latency GEMM test vs cuBLAS (merged)
https://github.com/vllm-project/vllm/pull/75723
- cuBLAS returns different bits for the same row depending on cuBLAS build (13.0.2.14 vs 13.4.0.1 vs 13.8.2.12), row count, card. Test switched to fp32 reference with atol 2e-3, rtol eps/2. Measured max needed atol 7.2e-4 at (6552,2304). [unverified]
- Lesson for us: never use a vendor GEMM as a bit reference.

### #70043 [S] copies of a prompt in one batch differ run-to-run with prefix caching (closed, fixed by #70473)
https://github.com/vllm-project/vllm/issues/70043 ; fix https://github.com/vllm-project/vllm/pull/70473 (merged 974bded, 2026-12-10)
- 10 GSM8K x 5 copies in one llm.chat: 26/50 rows bitwise across two processes; every differing row is a copy with a prefix hit. PC off 50/50. Same in VLLM_BATCH_INVARIANT=1 (varloop-research) -> not a batch-size effect.
- Root cause: scheduler marks blocks cached when scheduled (`allocate_slots`), so a request later in the same step can hit blocks this step's forward fills. Attention OK (K/V written in one launch, read in a later launch). Short conv is NOT: one launch of `_conv` stores each token's conv input into its cache slot AND reads the W-1 inputs before each request's first row from the same cache. A copy whose hit ends at p reads p-3..p-1 from slots the first copy writes in the same launch -> race. Same in SM90/SM100 CUDA conv_mix / allreduce_conv_mix. MambaManager already guards ("can't rely on blocks generated by other requests in the current step"); Inkling conv state is a SlidingWindowManager group without the guard.
- Fix: `same_step_hits=False` for InklingConvState; defer the hit one step; track physical block_ids cached this step; skip only the deferred request. Results 26/50 -> 50/50 on A100/H100/B200/GB10, hits kept. [unverified]
- #74329 [S] https://github.com/vllm-project/vllm/issues/74329 : v0.35.0 (2026-12-07) ships the bug; fix not in any release; independent repro 29/50 pre-fix, 50/50 post-fix; workaround --no-enable-prefix-caching.

### #70246 [S] short_conv prefill tiles ending in padding skip the conv cache (merged)
https://github.com/vllm-project/vllm/pull/70246
- Triton short_conv skips loading conv cache for tiles (steps >256 tokens) where no token is among the first W-1 of its request; decided from the request start of the tile's LAST row. Padding rows have request start 0 -> a real continuing row in a tile ending in padding convolved ZEROS instead of cached inputs. Max abs diff 2.5-3.6 in kernel test. Fix: use max request start in tile. Also explained 3 "no-hit" unstable rows in #70043 on GB10.

### #70529 [S] batch invariance for Inkling 2 on A100/H100/B200 (open) and #70471 [S] (open, sm_120)
https://github.com/vllm-project/vllm/pull/70529 ; https://github.com/vllm-project/vllm/pull/70471
- Main refuses VLLM_BATCH_INVARIANT for Inkling 2 (`not supported for INKLING_SCONV_SWA`). #70529 pins tiles/prologues/norms/linear k-groups, disables fused multicast all-reduce under BI (it switches algorithm by token count at TP2), on B200 cuts FA4 queries into 128-position-aligned tiles and makes Gluon decode reproduce FA4 bits; overrides aten::bmm.dtype (fp32 loop blend), aten::addmm.dtype (DSpark Markov head) on SM8x/ROCm; refuses loop_share_cache with >1 pass under BI.
- Cost of BI (median decode step, off->on): H100 c=1 6.26->8.42 ms, c=32 13.04->15.23; B200 3.89->4.82, 7.41->8.14 (1.24x/1.10x). A100 up to 2.89x at c=1. [unverified]
- Review (johnsonshi): `Inkling2MarkovHead.context/step` use torch.addmm(out_dtype=fp32) not covered by BI override -> later fixed.
- #70471: BI-mode wrapper via matmul_persistent; plan_attention unsplit, plan_decode_attention off, rel_attention BLOCK_N=64, attn_res always _attn_res_kernel. GB10 check: hits of 64/128/192 bit-exact, a 320-token hit still drifted 1.68 (unresolved in thread).

### #71086 [S] loop_share_cache=True: logprobs depend on chunk size (open)
https://github.com/vllm-project/vllm/issues/71086
- varloop-research, A100, eager, PC off, max_num_seqs=1, fixed-prefix teacher forcing: max_num_batched_tokens 4096 vs 8: max |dlogP| 5.53 nats (87.8% top-1) with share_cache=True vs 0.43 (96.3%) with share_cache=False. [unverified]
- Note even share_cache=False shows 0.43 nats max drift from chunk size alone in default (non-BI) mode.
- vLLM main loop.py:151-155 warns/refuses share_cache with >1 pass in some modes [S source].

## 2. KV / conv-state sizing and layout

- #69715 [S] https://github.com/vllm-project/vllm/issues/69715 : reported KV capacity ~4x below real. 48 conv-state caches (W=4) registered as SlidingWindowManager with sliding_window=4; admission reserves cdiv(window-1+extra+max_in_flight_tokens, block)+1 per conv group; max_in_flight=2x8192 -> 6x1026 blocks/request = 72% of reservation. Model needs: 8 full-attention passes (layers 5,23 once; 11,17 x3) x 8 KV heads x 128 x K+V x bf16 = 32 KiB/token [matches our spec]. GB10 reports ~76 KiB/token effective with fp8 KV. 
- #69280 [S] https://github.com/vllm-project/vllm/issues/69280 : "Add 7 padding layers, may waste at most 350%" (7 padding slots for 2 DSpark SWA layers). Planner breakdown at 262K (Zhangz1ye): full attn target+draft 9.000 GiB, SWA 3.118 GiB, short-conv 48 visits 13.526 GiB -> 0.158 GiB with sparse history. DSpark drafter adds ~4 KiB/token full-attention [unverified].
- #69444 [S, merged] https://github.com/vllm-project/vllm/pull/69444 : back only conv rows that can be read again; unread rows go to a reserved discard block. Reservation per conv group 4,098 -> 9 blocks at 16,384 in-flight tokens. Edge cases found in review: discard+null block at admission limit, CPU offload with local APC off needs conv tail, microbatching needs ordinary SW policy.
- #54703 [S] (v1 and DSv4) tiny-window SlidingWindowSpec conv state dominates admission reserve; conv state is dtype-pinned bf16 so fp8 KV gains are muted.
- #70988 [S, open] / #70973, #70987 (closed): dedicated BF16 ring-4 conv pool. Claims InklingConvState registers head_size padded 832 -> 1024 (+23%) [unverified; I could not derive 832 from our dims]. Ring index `slot = (idx+1)*W + (pos & (W-1))`, no RAW hazard since (pos-lag)&(W-1) != pos&(W-1) for lag 1..W-1; prefill/piecewise graphs write to scratch slot 0 then commit last min(W-1,qlen) tokens.
- #72323 [S] / #74353 [S] (ROCm): after a KV-connector external load followed by a long chunk, the W-1 positions before the chunk mapped to the null block -> chunk convolved garbage. Fix: back window below the load's end.
- #75094 [S, merged] (v1 + MTP generic): P/D transfer clips the lowest sliding-window block when MTP retained tokens span an extra block; D caches stale block under prompt hash -> attends to another request's KV. KV checksums miss it (same helper).
- #74434 [S, open]: NIXL disaggregated prefill must transfer sparse conv state at handoff.
- #71427 [S RFC]: per-request loop counts should only allocate per-loop KV for loops actually run (Dory, varloop). #70924 [S, closed]: per-request loop count for varloop-research; A100 BI: request alone == fixed-count server bitwise 40/40; mixed batch rows == alone 50/50; GSM8K first-400 at loops 1..5: 0.860/0.893/0.920/0.930/0.920 (per-request) vs 0.833/0.888/0.908/0.915/0.910 (one server per count). Closed by WoosukKwon: no production varloop use case.
- #70034 [S]: plan_decode_attention integer-division floors to 0 (FA4 fallback) when num_reqs*num_kv_heads > 6*num_sms; B300 throughput +24..+106% after flooring at 1 split.
- #70200 [S, merged]: two mbarrier bugs in SM100 rel-attention decode found by formal verification in Lean (TxVerify, https://github.com/mlc-ai/tx-verify ; blog https://blog.mlc.ai/2026/11/24/what-must-we-trust-verifying-production-gpu-kernels-with-a-core-assumption-split). (1) lazy rescale (alpha==1 when running max moves < 2^8) skipped waits on o_done phases (PTX rule violation); (2) empty splits (num_iters==0) exit before tcgen05_commit arrives. Split count chosen from batch only, so contexts < 18x128=2304 tokens have empty splits on B200. No observed wrong outputs.

## 3. Kernel memory-safety traps

- #74431 [S] / #74480 (open): int32 pointer-offset overflow in Inkling qkvr_prep `_q_kernel`: rows*HEAD_DIM or tokens*stride_x_t >= 2^31 -> illegal address. devanshi: `_rel_proj_throughput_kernel` wraps first: rel_out = tokens x heads x rel_extent, global layer (rel_extent 1024) faults at 32,769 tokens per step with 64 heads/GPU. Fix: program_id cast to int64. (v1 file, same pattern applies to any of our index math.)
- #49049 [S] (v1, GB10): (1) rel-bias score-mod gathers rel_logits[global_q_idx,...] with kv index clamped but q-row not; score_mod runs on all tile coordinates before masking -> OOB reads silently masked on unified memory, fault only at some shapes; (2) aux-stream KV write in fused_qkvr_prep races attention read. Also: warmup dummy block tables carry out-of-range ids into cache-indexed kernels.
- #62902 [S] (v1 ROCm) and #65734 [S] (generic ROCm): CUDA-graph padding rows: split-KV stage2 0/0 = NaN for empty rows; attention output allocated with torch.empty -> stale data in padding rows -> NaN router logits -> top-k index past routed experts -> memory fault in fused_moe; dynamic per-tensor FP8 scale max over padding rows corrupts real rows.
- #71588 [S, open]: Humming NVFP4 bmm passes tile-padded rows (2,176 at T=32) as valid_shape_m instead of routed rows (256) -> wrong tuning bucket. Perf only.
- #65111 [S] (v1): EP size not dividing expert count pads slots; loader indexed checkpoint with padding ids -> IndexError.
- #45320 [S]: NVFP4 MoE: missing per-expert activation scale (expert never routed in calibration) -> torch.empty/inf scale; layer-wide max scale -> every token NaN.
- #69199 [S] / #69200: Triton 3.8 on SM89 lowers fp32->e4m3 as truncate-to-fp16 then RNE: ~0.4% of values one e4m3 step off (3.1259 -> 3.0 instead of 3.25). Double rounding.
- #70950 [S] (CPU sgl-kernels): CVT_FP8_TO_BF16_EXT decodes E4M3 +-0 as +-2^-7 x scale. (#70966 subnormals, not opened.)

## 4. Numerics of the vLLM Inkling 2 path (source read, main 8cd19a63)

All [S] from mirrored files unless noted.
- Loop controller blend (ops/loop.py:1-10, 67-70, 154): `h = down(rms([dest, message]))` in bf16; `out = (1 - tanh(forget(h)))*dest + tanh(gain(h))*message` in fp32, "unfused as the reference", `enable_fp_fusion=False`, tanh = libdevice `tldevice.tanh` (precise), rsqrt via norm.rsqrt, division via tl.div_rn. PR #71920 (merged f07ca063, title says _tanh_approx) did NOT leave tanh.approx in ops/loop.py on main: lines 69-70 still call tldevice.tanh. Matches refmath keep=1-tanh(forget·h), gain=tanh(gain·h).
- PR #69028 (Add Inkling 2 Mini) [S]: every pass starts from the prelude's attention-residual state, keeps its own KV and conv state, from pass 2 on merges gated messages from the previous pass's two blocks into each core sublayer input; all four message reads of a layer run as one attention-residual read; merge in FP32 without FMA contraction fused with the sublayer RMSNorm. "Numerics follow the reference implementation (same dtypes, FP32 message merges; only reduction order differs). MoE matches bitwise given same inputs." [unverified claim]. GSM8K 1319: 96.8% DSpark / 96.7% no spec; NIAH 4K-1M 550/550 (TP4).
- model.py:1-10: residual blocks stored bf16; mixes fp32.
- #70924 [S]: "the coda reads the last pass's AttnRes blocks".
- Experts (moe.py ~200-330, activation.py): w13 interleaved, gate = low bf16 half (even column), up = high half (pairs<<16 / &0xFFFF0000); SiTU = ((softcap4(gate) * sigmoid_approx(gate_uncapped)) * softcap25(up)) * gamma, rounded to bf16 (activation.py:63-80). Softcap uses PTX tanh.approx.f32 with a correctly-rounded divide helper (activation.py:40-60). Routing weight applied inside SwiGLU before down proj. Each rank's fp32 combine rounded ONCE to bf16 before all-reduce. Padding tokens routed to no expert (output 0).
- NVFP4 weight global scale = weight_amax / weight_outer_scale_denominator (moe.py:213-219).
- NVFP4 activation quantization (Blackwell W4A4, ops/nvfp4.py:1-10, 95-130): per-token global scale amax/1536; per 16-element block try 6.0- and 4.0-based e4m3 block scales (clamped 448), keep the one with smaller abs reconstruction error ("fouroversix_mae"); ties keep 6 (strict <). Low nibble = even element. Hopper (moe_sm90/Humming) uses bf16 activations (W4A16) per #71430 description. => official numerics differ by GPU arch (W4A4 vs W4A16).
- MXFP8 activation quant (ops/mxfp8.py:16-28): per-32 group amax/448, clamp +-448.
- configs.py:70-71: vocab_size := unpadded_vocab_size (200058). Target logits are 200058 wide (#75376 comment).
- DSpark greedy Markov head (#70678 description): logits = bf16(softcap*tanh(bf16(base+bias)/softcap)), NaN and padded columns -> -inf, ties -> smallest global index.
- #49120 [S] (v1): Inkling folds muP divisor into a bespoke lm_head addmm emitting bf16 logits, silently dropping fp32 head_dtype. (Inkling 2 refmath says logits in f32; check our own head dtype.)
- #70442 [S]: Inkling 2 embed.weight raw row norm ~48; embed_norm must be applied after lookup; DFlash drafters that share embeddings without embed_norm get 0% acceptance.
- #73629 [S]: transformers implementation of Inkling 2 holds router mlp.gate.weight, *sconv.weight, controllers gain/forget weights in fp32 (checkpoint stores bf16), MXFP8 scales as float8_e8m0fnu (checkpoint uint8), dequantizes NVFP4 experts to bf16. => a transformers Inkling 2 exists [S of issue text; transformers repo not opened].
- #74643 [S] CPU reference backend (BF16 experts, dequant at load): GSM8K 0.9363 flexible; review notes torch.topk(sorted=True) does not guarantee NVIDIA's lower-expert-id tie-break (`_selection_keys`).
- #71430 [S] CPU AMX plugin: Xeon 6737P decode 30.5/64/136 tok/s at 1/4/16 distinct streams (identical-prompt benchmarks inflate MoE throughput: 242 vs 136). Notes nvidia/ applies routing weights inside SiTU vs fused-MoE driver applying at combine.

## 5. DSpark / drafts

- #69423 [S]: Inkling 2 instruct DSpark lives in mtp.safetensors, block_size 8, sample_from_anchor=false (fill-in) -> 7 drafts (first slot is the anchor). Old default gave 9 query rows. Base has no DSpark head (task header).
- #69028: GSM8K mean acceptance length 3.58 (Mini TP1). #69081 workaround run: 36.4% acceptance, AL 3.55 [unverified].
- #71059 [S] LDD19 data: Inkling verify width sweep; FULL decode graph reach = max_cudagraph_capture_size // (K+1); best K falls with concurrency (k=5 at 1 user, 2-3 at 32-64).
- #71067 [S]: DFlash2 draft must capture exactly target_layer_ids; Inkling 2 captures the input of each listed layer VISIT and appends the final-norm output as id num_layer_visits (48); off-by-one (+1) capture ids drop AL 3.84 -> 3.14. selector softcap after correction.
- #75376 [S]: dflash2 draft vocab 201024 vs target logits 200058 -> assert in rejection sampler after #61152 replaced min() with assert. Not a loader bug.
- #70940 [S]: DSpark draft KV stays bf16 by default because target's clipped unit-scale fp8 cache does not describe draft's unnormalized values; bound argument via Cauchy-Schwarz for opt-in fp8.
- #70154 [S] INT8 draft projections; #69802 [S] e4m3 decode weight copies on SM12x (+18% c=1 GB10, accuracy within noise) [unverified].
- #69081 / #69096 [S]: DSpark KV write via reshape_and_cache_flash missing SM120 kernel.

## 6. Perf data points (other hardware; for orientation only)
- #71920: _blend_rms_norm_kernel runs 48x per decode step, 5.9% of B200 kernel time at 14.7 us; BLOCK=next_pow2(2304)=4096 wastes 43.75% lanes; head+tail 2048+256 split -> 3.78 us.
- #70034, #69452 (Triton %16 recompiles stall cold start), #75377 (c=32 DSpark regression after 1,750 commits; cold JIT of _route_tokens_kernel etc.).
- #75861: RTX PRO 6000 measured 1,632 GB/s HBM, 308.5 TFLOP/s bf16 [unverified].

## 7. Traps for inkling-ix (summary; full cards in the structured result)
1. Same-launch conv read/write race on prefix hits (#70043).
2. Padded-tile conv-cache skip decision (#70246).
3. Conv history below a chunk start must be resident after any external load/handoff (#72323, #74434).
4. M/row-count-dependent kernel selection breaks spec-decode and prefix-cache bit equality (#70266, #70267, #75497).
5. Vendor GEMM not a bit reference (#75723).
6. int32 index overflow in q/rel prep (#74431).
7. Score-mod gathers on unmasked tile coordinates read OOB (#49049).
8. Padding rows: uninitialized output, 0/0 in empty splits, NaN router -> OOB expert (#62902, #65734).
9. Missing activation scales -> NaN (#45320).
10. fp32->e4m3 double rounding; e4m3 zero decode (#69199, #70950).
11. Draft/target vocab width mismatch 201024 vs 200058 (#75376).
12. Embed_norm forgotten on shared embeddings (#70442).
13. Draft capture layer ids off by one in visit space (#71067).
14. loop_share_cache chunk dependence (#71086) — Base forbids it anyway.
15. KV reservation conflating conv state with sliding window (#69715, #69280).
16. Empty split / skipped barrier phases (#70200).
17. Top-k tie-break must be lower expert id (#74643 review).
18. Prefix-cache hash must include loop count / pass config (#70924, #71427).

## 8. Things I could not do / open
- Did not enumerate PRs beyond 300 search hits (search rate limit 403). Title-scoped re-search not done.
- Did not open transformers repo to confirm Inkling 2 class (only #73629 text).
- 832 conv head width claim (#70988) not reconciled with our dims.
- No measurements on this Mac (forbidden/irrelevant).

## 9. Threads opened (body + all comments)
Issues: 70267, 70266, 70043, 74329, 75497, 69715, 69280, 54703, 54704, 49049, 74431, 71588, 65734, 71427, 71430, 75376, 75377, 69081, 51405, 69103, 69890, 73629, 69451, 71086, 70950, 69199, 62417.
PRs: 70473, 70246, 69444, 70529, 70471, 49120, 71920, 70924, 69028, 74643, 69423, 71067, 70678, 69096, 70831, 71059, 74480, 69200, 62902, 70200, 69452, 75723, 66167, 65111, 72323, 70988, 70581, 54705, 69802, 70034, 75861, 75094, 74434, 74749, 69956, 50897, 45320, 70154, 70940, 71478, 61413, 72566, 75638, 69486, 67325, 74353, 70442.
Source files (vLLM main 8cd19a63): inkling2/nvidia/ops/loop.py, ops/activation.py, ops/nvfp4.py, ops/mxfp8.py, moe.py, sconv.py, model.py header, configs.py; git log of ops/loop.py.
