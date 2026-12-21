# Traps from other engines and sources (backfill 2026-12-21)

One card per trap, deduplicated across reader families (llama.cpp issues/PRs, vLLM, SGLang, transformers, Unsloth/ggml, HF discussions, Mac ports, papers/community, verification, GPU/CPU hardware, ANE, private APIs).
"Verified" = a verifier opened the source and confirmed the root cause; "no" = claim unsupported or not checked (reason given).
Ladder levels per spec/00-principles.md. Family notes: docs/research/notes/<family>.md. Gap status: spec/13-research-gaps.md.

Cards: 127; verified yes: 122; verified no: 5.

## TRAP-01: Loop-slot weights lose companion tensors (per-expert NVFP4 scales) on passes 2-3
- **Link:** https://github.com/ggml-org/llama.cpp/pull/32704 ; https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/24
- **Root cause:** Slots 24-47 copied the physical layer before .scale tensors were attached; passes 2-3 ran NVFP4 experts with no outer scale. PPL 130.43 vs 7.6531, model still loads, no NaN.
- **Affected ix module:** ix-weights, ix-model (visit map)
- **Regression test idea:** At load, for every visit v assert the weight handle set (data, block scales, amax, outer_scale_denominator) is pointer-identical to phys(v). Golden pass-2/3 activations vs reference.
- **Ladder impact:** exact: silent wrong math on 2/3 of loop visits
- **Verified:** yes (llamacpp-issues, llamacpp-prs, unsloth-ggml, hf-discussions)

## TRAP-02: Tensors silently unconsumed by the loader
- **Link:** https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/2 ; https://github.com/ggml-org/llama.cpp/pull/32669
- **Root cause:** Loader read 714 of 734 GGUF tensors (skipped blk.0-19 ffn_gate_up_exps.scale); graph did not pass expert scales to the MoE op.
- **Affected ix module:** ix-weights
- **Regression test idea:** Consume every tensor in the safetensors header exactly once (1244 for Base); fail on unused or doubly used tensors; drop-one-scale negative test.
- **Ladder impact:** exact: garbage at plausible PPL
- **Verified:** yes (unsloth-ggml, hf-discussions)

## TRAP-03: Host staging copy shared across passes keeps all loop layers resident (~7 GB)
- **Link:** https://github.com/ggml-org/llama.cpp/issues/32910 ; https://github.com/ggml-org/llama.cpp/pull/33256
- **Root cause:** Scheduler cached one device copy per host weight; allocator lifetime extended from pass 1 to pass 3: 12 × 587.2 MiB = 7046 MiB.
- **Affected ix module:** ix-plan, ix-mem (buffer planner)
- **Regression test idea:** Planner property: peak transient bytes for a pass-major schedule ≤ max single-layer staging + KV; never scales with passes × loop layers.
- **Ladder impact:** memory/perf only
- **Verified:** yes

## TRAP-04: Caches, placement and byte models keyed by visit (48) instead of physical layer (24)
- **Link:** https://github.com/ggml-org/llama.cpp/issues/32744 ; https://github.com/ggml-org/llama.cpp/pull/33130 ; https://github.com/unslothai/llama.cpp/pull/410 ; https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/2
- **Root cause:** MoE cache stored loop experts 3× (~28k MiB vs 15.5k buffer; +48-65% t/s after dedupe, bit-identical); host→GPU 541.9→247.3 MiB/token when keyed by layer; layer split put 20 GiB on GPU0 vs 0.9 GiB.
- **Affected ix module:** ix-plan, ix-weights (residency, SSD/expert cache)
- **Regression test idea:** Residency/cache key = (physical_layer, expert). Resident expert bytes = sum over 24 layers. Byte model counts looped experts ×3 reads per token, ×1 residency.
- **Ladder impact:** perf/memory only
- **Verified:** yes

## TRAP-05: Per-visit KV/conv state placed by slot index, away from shared weights
- **Link:** https://github.com/ggml-org/llama.cpp/issues/32718 ; https://github.com/ggml-org/llama.cpp/pull/33058 ; https://github.com/ggml-org/llama.cpp/pull/34412
- **Root cause:** Layer split over 48 slots put pass-2/3 state on a different device from weights: 265 vs 17 graph splits, +32-49% decode after fix, greedy byte-identical.
- **Affected ix module:** ix-kv, ix-plan (residency)
- **Regression test idea:** Plan invariant: each visit's KV, conv ring and weights share one residency domain; zero cross-domain copies per decode step.
- **Ladder impact:** perf only
- **Verified:** yes

## TRAP-06: Op-offload of host experts in loop layers gives garbage that persists through the prefix cache
- **Link:** https://github.com/ggml-org/llama.cpp/issues/32778 ; https://github.com/ggml-org/llama.cpp/issues/32710 ; https://github.com/ggml-org/llama.cpp/pull/32807 ; https://github.com/unslothai/llama.cpp/pull/396
- **Root cause:** Offload copied only experts used by the first node reading a shared host weight; later passes read stale experts → NaN/"?"/"!" from the first token after a ≥32-token micro-batch. Corrupt KV/conv reused by prefix cache until restart.
- **Affected ix module:** ix-kv (prefix cache), ix-moe, ix-weights
- **Regression test idea:** Inject NaN in one visit's output; assert prefix entry invalidated, never reused. Byte-hash shared weight buffers after every 32-token batch.
- **Ladder impact:** exact: correctness
- **Verified:** yes

## TRAP-07: Later passes must restart from the prelude snapshot
- **Link:** https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/30 ; SGLang inkling2.py:372-373 @ffc106df
- **Root cause:** Each pass_idx>0 resets AttnRes state to (prelude_partial, prelude_blocks). Continuing from the previous pass still gives fluent text but is a different model.
- **Affected ix module:** ix-model
- **Regression test idea:** Golden: block list at visits 18/30 equals visit-6 list bitwise; mutation test (continue from previous pass) must change logits.
- **Ladder impact:** L0: different model if violated
- **Verified:** yes

## TRAP-08: Message bank skips one block and appends the partial
- **Link:** SGLang inkling2.py:370 @ffc106df ; https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/30
- **Root cause:** bank = (*blocks[len(prelude_blocks)+1:], partial); an off-by-one changes messages silently.
- **Affected ix module:** ix-model
- **Regression test idea:** Unit test on synthetic stack vs Lean-emitted index list; per-pass messages vs SGLang dump.
- **Ladder impact:** L0
- **Verified:** yes

## TRAP-09: Cross-pass message query rows interleaved Q/K/V/MoE
- **Link:** SGLang inkling_common/inkling2_loop.py:40 @ffc106df ; https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/99
- **Root cause:** Queries = stack(q[0::2], kv[0::2], kv[1::2], q[1::2]) → [12][4][2304] in q,k,v,mlp order. Permuted rows still give fluent text.
- **Affected ix module:** ix-weights, ix-model
- **Regression test idea:** Golden per-stream beta and message vectors at layers 6 and 12 in pass 2; permuted mapping must fail.
- **Ladder impact:** L0
- **Verified:** yes

## TRAP-10: attn_res.attn_queries.i belongs to layer i+1
- **Link:** https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/30
- **Root cause:** Layer 0 has no attention mixture; attention query bank offset by one, mlp_queries.i indexed by layer.
- **Affected ix module:** ix-weights
- **Regression test idea:** Name→(layer, role) table from Lean; assert 23 attn_queries and 24 mlp_queries; compare per-layer mix weights with SGLang dump.
- **Ladder impact:** L0
- **Verified:** yes

## TRAP-11: Local layers need three distinct Q/K/V input streams in passes ≥2
- **Link:** SGLang models/inkling2.py:122-136 @ffc106df
- **Root cause:** _attention_input splits the local depth-mix stream into three, each mixed with a different controller message, each attn_norm-ed. One stream is a plausible wrong simplification.
- **Affected ix module:** ix-model
- **Regression test idea:** k_raw/v_raw at local layer 7 pass 2 vs reference; must differ from q-stream projections.
- **Ladder impact:** L0
- **Verified:** yes

## TRAP-12: No zero running-sum source at block start
- **Link:** SGLang inkling_common/inkling2_attn_res.py:120-131,160-165 @ffc106df
- **Root cause:** Goodfire notation lists the running sum as a source; at a block's first layer it is zero. SGLang has no such source (previous block is still the partial). Extra zero source adds exp(0) to the softmax.
- **Affected ix module:** ix-model (attn-res), ix-interp decomposition
- **Regression test idea:** Layers 6/12/18 vs refmath AR with exactly |blocks|+1 sources; variant with zero source must fail.
- **Ladder impact:** exact
- **Verified:** yes

## TRAP-13: Ignoring loop_config (only in text_config) or pass count
- **Link:** https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/99 ; https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/models/inkling2_loop/modular_inkling2_loop.py#L117-L127
- **Root cause:** Decoder reading num_hidden_layers runs 24 visits, fluent but wrong. HF only requires loop_num_passes≥1, ignores is_varloop, derives global layers from (i+1)%6==0.
- **Affected ix module:** ix-spec, ix-plan, ix-search
- **Regression test idea:** Loader asserts text_config.loop_config == {6,18,3,64,false} for Base; refuse passes≠3 in exact mode; assert local_layer_ids and boolean arch flags equal kernel constants.
- **Ladder impact:** L0; fewer passes only as labelled lossy knob
- **Verified:** yes

## TRAP-14: Post-hoc early exit / pass-count changes break the fixed 3-pass model
- **Link:** https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/98 ; https://thinkingmachines.ai/news/inkling-2-mini/
- **Root cause:** is_varloop=false. Ungated pass-2 exit KL 0.82; gated p≥0.99 covers 10% of tokens with 4.2% disagreement. TML: fixed pass count only.
- **Affected ix module:** ix-search, ix-plan
- **Regression test idea:** Pass count fixed at 3 for Base unless a KL gate passes; 2-pass mode reports KL and is never chosen silently.
- **Ladder impact:** lossy knob
- **Verified:** yes

## TRAP-15: Cross-pass KV sharing changes semantics (prefill vs decode, chunk size)
- **Link:** https://github.com/ggml-org/llama.cpp/issues/32768 ; https://github.com/vllm-project/vllm/issues/71086 ; https://github.com/huggingface/transformers/pull/51161 ; https://arxiv.org/abs/2607.15456
- **Root cause:** Pass p+1 overwrites pass p KV; chunk-size drift 5.53 vs 0.43 nats (vLLM); final-loop reuse collapsed GSM8K to 0 on Ouro. HF #51161 "byte-identical" on 128 greedy tokens is not a proof. Mini trained with independent caches.
- **Affected ix module:** ix-kv, ix-plan (FAST modes)
- **Regression test idea:** Refuse share-cache when is_varloop=false unless experiment flag; if offered, measure per-token KL vs per-pass KV on >4k prompts and ub=1 vs ub=512 sensitivity.
- **Ladder impact:** lossy only, never exact
- **Verified:** yes

## TRAP-16: Prefix-cache key must include pass config and model variant
- **Link:** https://github.com/vllm-project/vllm/pull/70924
- **Root cause:** Per-pass caches differ by pass count; vLLM salts hashes by loop count.
- **Affected ix module:** ix-kv prefix radix tree
- **Regression test idea:** Entries from a 2-pass self-draft never hit a 3-pass request; hash includes (passes, weights hash, dtype profile).
- **Ladder impact:** silent wrong reuse
- **Verified:** yes

## TRAP-17: Looped geometry lost on save/load
- **Link:** https://github.com/ggml-org/llama.cpp/issues/34081
- **Root cause:** Saver writes block_count as expanded slots with no loop keys; two opposite block_count conventions across looped archs.
- **Affected ix module:** ix-weights (repack/cache format)
- **Regression test idea:** Round-trip repack→save→load: visit map phys(v) for v in 0..47 and tensor set identical; reject inconsistent loop metadata.
- **Ladder impact:** load correctness
- **Verified:** yes

## TRAP-18: w13 is row-interleaved gate/up
- **Link:** https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/8 ; https://github.com/sgl-project/sglang/pull/56081
- **Root cause:** Slab is [g0,u0,g1,u1,…]; half split keeps bytes and amax checks green but gives PPL 12881 vs 30.4 (Small); four SGLang sites drifted (3.7 vs 0.51 bits/byte).
- **Affected ix module:** ix-weights, ix-kernels (SwiGLU)
- **Regression test idea:** One layout enum from ix-weights to every expert kernel; known w13 with distinct rows gives act from rows 2j/2j+1; 1K-token PPL smoke.
- **Ladder impact:** L0: garbage
- **Verified:** yes

## TRAP-19: Expert outer scale applied as reciprocal; quant metadata read from the wrong file
- **Link:** https://github.com/sgl-project/sglang/pull/53269 ; https://github.com/sgl-project/sglang/issues/50583
- **Root cause:** BF16 expansion multiplied by denominator/amax; generic modelopt metadata in config.json won over hf_quant_config.json inkling2 groups.
- **Affected ix module:** ix-weights
- **Regression test idea:** Dequantize one row of layer 0 (NVFP4) and 20 (MXFP8) vs independent decode with amax/2688; assert quant_method=inkling2 from hf_quant_config.json.
- **Ladder impact:** L0
- **Verified:** yes

## TRAP-20: Missing/zero/non-finite scale turns a layer NaN
- **Link:** https://github.com/vllm-project/vllm/pull/45320
- **Root cause:** Uncalibrated expert gets empty or inf scale; layer-wide max poisons every token (generic NVFP4).
- **Affected ix module:** ix-weights
- **Regression test idea:** At load, every w13/w2 weight_amax, weight_scale, outer_scale_denominator finite and >0 for all 128×24 experts; fail closed.
- **Ladder impact:** garbage
- **Verified:** yes

## TRAP-21: Folding the tiny NVFP4 outer scale into fp16 weights underflows
- **Link:** https://github.com/ggml-org/llama.cpp/pull/33604
- **Root cause:** Per-expert amax/2688 scales ~4e-5..2e-4; e2m1×e4m3×outer in fp16 gives subnormals: 6.6% relative RMS on Hexagon.
- **Affected ix module:** ix-cspec, ix-kernels experts_nvfp4
- **Regression test idea:** Apply outer scale in f32 epilogue; compare vs fp64 over all experts; flag any fp16 subnormal.
- **Ladder impact:** exact mode must keep outer scale out of fp16 operands
- **Verified:** yes

## TRAP-22: MX E8M0 scale under/overflow when upcast to fp16
- **Link:** https://github.com/triton-lang/triton/pull/12226
- **Root cause:** Triton _upcast_from_mxfp converts the scale to fp16, which holds only 2^-24..2^15.
- **Affected ix module:** ix-kernels experts_mxfp8
- **Regression test idea:** Scan all MXFP8 scale exponents; out-of-range → f32 path; bit-exact vs f32 reference.
- **Ladder impact:** exact (wrong weights in 4 layers)
- **Verified:** yes

## TRAP-23: fp32→e4m3 double rounding and e4m3 ±0 decode bugs
- **Link:** https://github.com/vllm-project/vllm/issues/69199 ; https://github.com/vllm-project/vllm/issues/70950
- **Root cause:** SM89 Triton truncates to f16 then RNE (≈0.4% one step off); a CPU kernel decoded ±0 as ±2^-7·scale.
- **Affected ix module:** ix-cspec codecs, ix-kernels
- **Regression test idea:** Exhaustive 256 e4m3 and 16 e2m1 decode; random fp32 encode vs exact RNE incl. ±0, subnormals, ties.
- **Ladder impact:** exact
- **Verified:** yes

## TRAP-24: Lossy conversions labelled near-lossless (MXFP8 → Q8_0, default GGUF requant)
- **Link:** https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/29 ; https://github.com/ggml-org/llama.cpp/pull/33062
- **Root cause:** ggml has no MXFP8 type; default conversion goes NVFP4→F32→other quant; UD-Q8_K_XL holds no 8-bit tensor. Most GGUFs are not the checkpoint's weights.
- **Affected ix module:** ix-bench B2, ix-weights
- **Regression test idea:** Record each reference GGUF's quant recipe; per-tensor dequant vs our decoder; run manifest lists storage type per tensor.
- **Ladder impact:** baseline accuracy comparisons invalid if requantised
- **Verified:** yes

## TRAP-25: bf16→fp16 widening is not exact
- **Link:** https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/8
- **Root cause:** 0.33-0.40% of Small's bf16 dense weights are fp16 subnormals, some underflow to 0.
- **Affected ix module:** ix-numerics
- **Regression test idea:** Static check: no exact-mode kernel converts bf16 weights or residual/AttnRes accumulators to fp16; load-path round-trip identity.
- **Ladder impact:** L1 (fp16 widening is L4)
- **Verified:** yes

## TRAP-26: Quantized activation path is chaotic
- **Link:** https://github.com/onatm/rustling/blob/main/docs/internals.md
- **Root cause:** Last-bit differences flip FP4 activation codes; over 48 visits hidden states drift ~25% apart.
- **Affected ix module:** ix-numerics, ix-kernels, ix-runtime (prefix cache)
- **Regression test idea:** Bitwise chunk invariance (1/64/512/whole), batch invariance (B=1 vs 8), resume invariance in quantized mode; FAST mode gated on KL/top-1, not hidden states.
- **Ladder impact:** fixed reduction trees required for C-mode
- **Verified:** yes

## TRAP-27: bf16-activation MoE is not the trained function
- **Link:** https://thinkingmachines.ai/blog/end-to-end-4-bit-training/ ; https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/core_model_loading.py#L831-L875
- **Root cause:** Training quantized expert activations (NVFP4, Four Over Six, per-token outer); HF and HF's SGLang goldens dequantize experts to bf16 (W4A16).
- **Affected ix module:** ix-ref, ix-kernels MoE, ix-bench
- **Regression test idea:** Run ix-ref in both modes on a fixed Base corpus; per-token KL/top-1; label every external golden with its mode.
- **Ladder impact:** defines the top rung
- **Verified:** yes

## TRAP-28: NVFP4 factor precision (bf16 global factor in MLX fallback)
- **Link:** https://raw.githubusercontent.com/ml-explore/mlx/main/mlx/ops.cpp
- **Root cause:** Claim: MLX fallback computes global_scale/2688 in bf16. MacInfer ADR-066 (f32 factor applied to row sum) and ADR-069 (no 0x7F NaN code; half trick decodes 0x7F as 480) confirmed.
- **Affected ix module:** ix-kernels, ix-weights
- **Regression test idea:** fp64 dequant of every expert in layers 0 and 19 vs kernel rows; assert factor f32-exact; assert no E4M3 0x7F/0xFF at load.
- **Ladder impact:** exact rung: f32 factor
- **Verified:** no (central MLX bf16 claim not found in ops.cpp)

## TRAP-29: Router renorm gives NaN when all selected sigmoid scores underflow
- **Link:** https://github.com/sgl-project/sglang/issues/51102 ; https://github.com/sgl-project/sglang/pull/38320
- **Root cause:** sigmoid(x)/sum in fp32 underflows to 0/0 at x≈−100; selection uses biased scores, weights raw logits. Production CUDA JIT epilogue also affected; issue open.
- **Affected ix module:** ix-kernels router epilogue, ix-numerics cspec
- **Regression test idea:** All 8 selected logits = −50/−100/−300/−1e30 with large biases; expect 1/8 each vs fp64 log-domain reference; finite, sum = route_scale.
- **Ladder impact:** L1: cspec must use log-domain form (refmath L25)
- **Verified:** yes

## TRAP-30: NaN router row selects padding columns → OOB expert ids
- **Link:** https://github.com/sgl-project/sglang/pull/55900 ; https://github.com/vllm-project/vllm/pull/62902
- **Root cause:** −NaN keys below −inf in bit-ordered top-k → ids N..N+7; padding rows with uninitialised attention output / 0/0 split combine give NaN gates.
- **Affected ix module:** ix-kernels top-k, attention combine, ix-monitor
- **Regression test idea:** Inject +NaN, −NaN (0xFFC00000), inf, inf−inf rows; ids in [0,128); finite rows unchanged; padded rows filled with garbage leave real rows bitwise unchanged.
- **Ladder impact:** safety in all modes
- **Verified:** yes

## TRAP-31: Router bias is selection-only
- **Link:** https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/8
- **Root cause:** Top-8 on sigmoid+bias; weights renormalise unbiased sigmoid scores × route_scale 8.
- **Affected ix module:** ix-kernels router
- **Regression test idea:** Logits where bias changes selection order; check ids and weights vs refmath and SGLang route_topk dump.
- **Ladder impact:** L0
- **Verified:** yes

## TRAP-32: BF16 router turns distinct scores into ties
- **Link:** https://github.com/huggingface/transformers/issues/50599
- **Root cause:** bf16 sigmoid/bias rounds logits 6-10 to 1.0; set depends on device tie-breaking. HF keeps gate weight and bias in fp32.
- **Affected ix module:** ix-kernels router, ix-ref
- **Regression test idea:** bf16-exact logits 6.25..10: selected set = f64 reference {6,7}.
- **Ladder impact:** exact: f32 routing
- **Verified:** yes

## TRAP-33: Top-k ties must go to the lower expert id
- **Link:** https://github.com/vllm-project/vllm/pull/74643
- **Root cause:** torch.topk does not guarantee NVIDIA's lower-id tie-break.
- **Affected ix module:** ix-kernels router_topk, ix-ref, Lean spec
- **Regression test idea:** Equal scores at the 8th/9th boundary select the lower index in Metal, CPU ref and Lean.
- **Ladder impact:** exact routing
- **Verified:** yes

## TRAP-34: SwiGLU uses sigmoid of the UNCAPPED gate
- **Link:** SGLang inkling2_moe.py:79-89 @ffc106df ; https://github.com/huggingface/transformers/pull/51062
- **Root cause:** out = 4tanh(g/4)·sigmoid(g)·25tanh(u/25). Draft HF Metal experts read caps from attributes that no longer exist after #52163 (default 0.0).
- **Affected ix module:** ix-kernels experts
- **Regression test idea:** |g|>4, |u|>25 vector test bitwise; uncapped/wrongly-capped variants must fail; apply to community ports before using as baselines.
- **Ladder impact:** L0/L1
- **Verified:** yes

## TRAP-35: SWA decode reads 1023 keys instead of 1024
- **Link:** https://github.com/sgl-project/sglang/pull/54027
- **Root cause:** Window pool keeps window−1 keys; decode rail ended at current token with 1023, so decode disagreed with prefill from length 1024.
- **Affected ix module:** ix-kv rings, ix-kernels decode attention
- **Regression test idea:** Prompts 1018..1030: decode logits = full prefill bitwise on all 40 local visits.
- **Ladder impact:** L1
- **Verified:** yes

## TRAP-36: Sliding-window convention depends on speculative algorithm
- **Link:** SGLang inkling2.py:507-509 @ffc106df
- **Root cause:** get_attention_sliding_window_size returns window under DSPARK, window−1 otherwise.
- **Affected ix module:** ix-model attention, ix-spec
- **Regression test idea:** Golden dumps in both modes for >1025-token prompt; diff at distances 1023/1024; pin our convention with a cited test.
- **Ladder impact:** exact vs CUDA anchor
- **Verified:** yes

## TRAP-37: hybrid_sliding mask maps local layers to a full causal mask
- **Link:** https://github.com/huggingface/transformers/pull/51231
- **Root cause:** sliding_attention mapped to create_causal_mask: shape crash or local layers attending past 1024.
- **Affected ix module:** ix-kernels masks, ix-kv rings
- **Regression test idea:** 1500-token prompt: attention mass at distance ≥1024 exactly 0 on every local visit; ring path = dense masked reference.
- **Ladder impact:** exact
- **Verified:** yes

## TRAP-38: Local KV ring sized to the window overwrites rows in chunked prefill
- **Link:** https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning
- **Root cause:** Ring of 1024 rows; a chunk writes rows before earlier rows of the same chunk finish reading → future-token leak (Strata PR #7098 sizes ring = window + chunk).
- **Affected ix module:** ix-kv, ix-kernels local attention prefill
- **Regression test idea:** 3000-token prefill at chunks 512/1000/1500 and token-by-token; equal within C band; ring-wrap fuzz with chunk > window.
- **Ladder impact:** exact
- **Verified:** yes

## TRAP-39: New K/V rows not appended when no query attends (window edge)
- **Link:** https://github.com/TensorLean/TensorLean#correctness-bugs-found-by-tensorlean
- **Root cause:** FA2 #3239, FA3 #3136: append tied to the attention loop.
- **Affected ix module:** ix-kv (rings, spec append, chunked prefill)
- **Regression test idea:** Chunk >1024 into a local ring: every slot equals reference K/V for [n−1024, n); repeat with speculative append + reject.
- **Ladder impact:** exact
- **Verified:** yes

## TRAP-40: SWA visits allocated at full sequence length
- **Link:** https://arxiv.org/abs/2611.29092 ; https://huggingface.co/blog/reflexivity/fast-inkling-2-mini-1m-context-on-metal-and-cuda
- **Root cause:** Stock oMLX grew KV for all 48 visits (6.05 GiB at 32K, OOM ~64K on 32 GB); O(T) local KV is 34 GiB at 1M vs constant 0.33 GiB rings + conv.
- **Affected ix module:** ix-kv
- **Regression test idea:** KV bytes = 8 global visits × 2 × 8 × 128 × dtype × T + constant; resident memory slope from 16K to 128K equals the global term only.
- **Ladder impact:** memory
- **Verified:** yes

## TRAP-41: KV reservation treats conv state as sliding window (over-reserves)
- **Link:** https://github.com/vllm-project/vllm/issues/69715
- **Root cause:** 48 conv states registered as SlidingWindowManager groups took 72% of per-request reservation.
- **Affected ix module:** ix-kv sizing, ix-plan admission
- **Regression test idea:** Planner memory for N tokens = 32 KiB·N + rings + 48·4·3 conv rows; compare with allocation.
- **Ladder impact:** capacity
- **Verified:** yes

## TRAP-42: KV cache rounding point must match reference
- **Link:** https://github.com/macinfer/macinfer/blob/main/docs/adr/ADR-080-inkling-2-mini-bfloat16-kv-cache.md
- **Root cause:** transformers rounds k/v to bf16 after clip and value norm, then caches; f32 cache moves logits by row error 2.7e-2.
- **Affected ix module:** ix-kernels kv write, ix-ref
- **Regression test idea:** K/V cache rows bitwise = bf(clip(conv(k))); f32-cache build must differ.
- **Ladder impact:** exact rung: bf16 at that point
- **Verified:** yes

## TRAP-43: Padded rows written into KV slot 0 poison masked attention (0·NaN)
- **Link:** https://github.com/sgl-project/sglang/issues/46572
- **Root cause:** Fused prologue stored K/V for padding rows at loc=0; masked score 0·NaN; Gumbel sampling silently emits "!" with NaN logprobs.
- **Affected ix module:** ix-kv, ix-kernels attention prologue, ix-runtime
- **Regression test idea:** Padded bucket with NaN padding: slot-0 bytes unchanged, real KV bitwise = unpadded run; decode past 1024 finite.
- **Ladder impact:** L1: mask = skip, not multiply
- **Verified:** yes

## TRAP-44: NaN K/V rows poison later requests
- **Link:** https://github.com/unslothai/llama.cpp/pull/615
- **Root cause:** Masked cells still enter math: NaN + −inf = NaN, 0·NaN = NaN; freed cells stay in the window.
- **Affected ix module:** ix-kv, attention kernels
- **Regression test idea:** Write NaN into a freed cell; another sequence covering it gives bit-identical output to a clean run. Use select masking.
- **Ladder impact:** exact
- **Verified:** yes

## TRAP-45: NaN when a row's first block or all keys are masked
- **Link:** https://github.com/TensorLean/TensorLean#correctness-bugs-found-by-tensorlean
- **Root cause:** FA2 #3191 NaN out / inf LSE for fully masked rows (Liger #1660 not checked).
- **Affected ix module:** ix-kernels softmax/sink fold, sampler
- **Regression test idea:** All-masked chunk: sink-seeded fold finite and = ix-ref; vocab softmax with first 4096 logits −inf.
- **Ladder impact:** exact
- **Verified:** yes

## TRAP-46: Split-KV combine skips writes, overruns, or races (lazy rescale barrier, empty splits)
- **Link:** https://github.com/TensorLean/TensorLean#correctness-bugs-found-by-tensorlean ; https://github.com/vllm-project/vllm/pull/70200
- **Root cause:** FA3 #3243 num_splits==1 returns without writing; FA2 #3190 LSE past end; vLLM SM100 decode: lazy rescale (max moves <2^8) skipped barrier wait; empty splits exited before async arrival (found with Lean/TxVerify).
- **Affected ix module:** ix-kernels attention_global split-KV, tile DSL semantics
- **Regression test idea:** Sweep num_chunks {1,2,odd}, rows not multiple of tile, context shorter than split count, slowly moving max; NaN-poison outputs; encode barrier phases in DSL model.
- **Ladder impact:** race/UB
- **Verified:** yes

## TRAP-47: Zero-length / empty-batch edge cases
- **Link:** https://github.com/TensorLean/TensorLean#correctness-bugs-found-by-tensorlean
- **Root cause:** FA3 #3184 divide by zero with no key; DeepGEMM #530 all context_lens 0 OOB; empty/0-column page tables OOB.
- **Affected ix module:** ix-kernels, ix-kv, ix-runtime
- **Regression test idea:** seq_len 0, all-empty batch, empty block table, single token under Metal validation: defined result, no OOB.
- **Ladder impact:** UB
- **Verified:** yes

## TRAP-48: Score-mod / bias gathers on unmasked tile coordinates
- **Link:** https://github.com/vllm-project/vllm/issues/49049
- **Root cause:** rel_logits gather clamped kv index but not q row, ran before masking; OOB reads land silently in live allocations on unified memory.
- **Affected ix module:** ix-kernels relbias
- **Regression test idea:** Guard-page buffers / shader validation with overhanging tiles; masked lanes never load.
- **Ladder impact:** silent corruption
- **Verified:** yes

## TRAP-49: Dense relative-position bias materialisation
- **Link:** https://github.com/ggml-org/llama.cpp/pull/32694 ; https://github.com/ggml-org/llama.cpp/issues/32757 ; https://github.com/unslothai/llama.cpp/pull/385 ; https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/20
- **Root cause:** {1025,H,T} expanded to {H,n_kv,T} F32: 17.3 GiB at n_kv 89,630/ub 1024; 2772 MiB at 8K; OOM at 105K; 52.8 GB compute buffer at 1M/4 slots; ~10 MiB per 1K ctx reserve.
- **Affected ix module:** ix-kernels relbias + attention, ix-plan
- **Regression test idea:** Bias from 1025-entry per-head table + distance index inside the tile; planner scratch O(T·H·D + table), no n_kv·T term; peak scratch constant 32K vs 512K.
- **Ladder impact:** memory; exact if same add order
- **Verified:** yes

## TRAP-50: Host-side relative-position index rebuilt per ubatch
- **Link:** https://github.com/ggml-org/llama.cpp/pull/34891
- **Root cause:** I32 [n_kv,T] distance index built on CPU and uploaded: ~20 ms and 67 MB per 512-token ubatch at 32K; float-cast index exact only below 2^24.
- **Affected ix module:** ix-kernels relbias, ix-runtime
- **Regression test idea:** Distance computed in-kernel with integer math; bitwise vs reference incl. ring cells and positions near 2^24.
- **Ladder impact:** speed
- **Verified:** yes

## TRAP-51: Short ubatches at long context take an unreserved path
- **Link:** https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/20
- **Root cause:** Reserve assumed banded path; ≤32-token decode/draft/tail batches took dense path at runtime → OOM at first generated token after ~400K prefill.
- **Affected ix module:** ix-plan, ix-kv
- **Regression test idea:** Pre-allocate worst case over (batch 1..B, ctx ≤ max); fill to max, decode 1 and verify 7 with no allocation after warmup.
- **Ladder impact:** reliability
- **Verified:** yes

## TRAP-52: Quantised KV cache larger than F16
- **Link:** https://github.com/unslothai/unsloth/issues/18833
- **Root cause:** Banded path did not accept q8_0 K/V, dense path ran instead.
- **Affected ix module:** ix-kv, ix-kernels
- **Regression test idea:** Every planned KV dtype read natively in-tile; no shadow buffer bigger than one tile.
- **Ladder impact:** lossy KV is FAST rung
- **Verified:** yes

## TRAP-53: llama.cpp KV memory far above theoretical global KV
- **Link:** https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/28
- **Root cause:** ~146 KB/token wired with q8_0 KV vs ~17 KB/token for 8 global visits [E]; 4 slots share a pool, so per-slot reading ambiguous; cause unknown.
- **Affected ix module:** ix-kv, ix-plan
- **Regression test idea:** Assert KV bytes = 32 KB·ctx + rings + conv at allocation; constant local memory past 1024.
- **Ladder impact:** memory
- **Verified:** no (146 KB confirmed; interpretation and 26.6 GB figure not)

## TRAP-54: Query position off by one after in-place cache update
- **Link:** https://github.com/huggingface/transformers/pull/51657
- **Root cause:** Inkling 1 StaticCache built q_positions after cache.update; tau and rel bias used position+1 (~3e-3 logits).
- **Affected ix module:** ix-model (tau, rel bias), ix-kv
- **Regression test idea:** Prefill t+1 vs prefill t + decode 1 agree; assert tau input pos = t and distance = i − j.
- **Ladder impact:** exact
- **Verified:** yes

## TRAP-55: Context-checkpoint restore breaks contiguity
- **Link:** https://github.com/unslothai/unsloth/issues/24213
- **Root cause:** Restore wrote back only the SWA window packed from cell 0; contiguity check failed; every later turn took the slow path.
- **Affected ix module:** ix-kv (F-PREFIX)
- **Regression test idea:** Restore then decode: KV positions, ring offsets, conv state byte-equal to uninterrupted run; same kernels chosen.
- **Ladder impact:** exact prefix reuse
- **Verified:** yes

## TRAP-56: Short-conv state read and written in the same launch
- **Link:** https://github.com/vllm-project/vllm/issues/70043 ; https://github.com/vllm-project/vllm/pull/70473
- **Root cause:** Same-step prefix hit on blocks being filled; conv kernel stores inputs and reads W−1 prior inputs in one launch.
- **Affected ix module:** ix-kv, ix-sched (F-PREFIX)
- **Regression test idea:** 5 copies of a prompt + shared system prompt, prefix on vs off, bitwise across runs and shuffled threadgroup order.
- **Ladder impact:** breaks hit == recompute
- **Verified:** yes

## TRAP-57: In-place conv state alias unsafe when threads split the sequence
- **Link:** https://github.com/ggml-org/llama.cpp/pull/33504 ; https://github.com/ggml-org/llama.cpp/pull/33595 ; https://github.com/ggml-org/llama.cpp/pull/33060
- **Root cause:** Fused conv output aliases input/state; safe only if one thread walks the whole sequence; prefill must copy the K−1 old values first.
- **Affected ix module:** ix-kernels sconv
- **Regression test idea:** in == out buffers for prefill chunks with >1 thread per sequence; bitwise vs reference.
- **Ladder impact:** exact
- **Verified:** yes

## TRAP-58: Padded prefill tile decides "no conv history" from the padding row
- **Link:** https://github.com/vllm-project/vllm/pull/70246
- **Root cause:** Tile skip used the request start of its last row; padding has start 0.
- **Affected ix module:** ix-kernels sconv, ix-plan chunking
- **Regression test idea:** Continuing request in last tile + padding rows; sweep chunk boundary across tile edges; bitwise vs full sequence.
- **Ladder impact:** silent drift
- **Verified:** yes

## TRAP-59: Conv history below chunk start missing after external load / restore
- **Link:** https://github.com/vllm-project/vllm/pull/72323
- **Root cause:** After a KV-connector load the W−1 positions before the next chunk mapped to a null block.
- **Affected ix module:** ix-kv SSD tier / snapshot restore
- **Regression test idea:** Restore prefix from SSD, prefill long chunk; conv state of 3 prior positions = recompute for all 48 visits × 4 streams.
- **Ladder impact:** exact on resume
- **Verified:** yes

## TRAP-60: Short conv leaks across packed sequences
- **Link:** https://github.com/huggingface/transformers/issues/51205 ; https://github.com/huggingface/transformers/pull/51986
- **Root cause:** Inkling 1 dropped seq_idx; Inkling 2 PyTorch dynamic-conv path mixes packed sequences (only hub kernel separates; fix PR closed).
- **Affected ix module:** ix-kernels sconv, ix-kv, ix-runtime batched prefill
- **Regression test idea:** Pack A and B: B bit-identical to B alone, independent of A, for all 4 conv kinds and 3 passes.
- **Ladder impact:** exact
- **Verified:** yes

## TRAP-61: Rejected speculative drafts overwrite short-conv state; tree verify corrupts siblings
- **Link:** https://huggingface.co/blog/reflexivity/fast-inkling-2-mini-1m-context-on-metal-and-cuda ; https://arxiv.org/abs/2612.10513 ; https://github.com/sgl-project/sglang/issues/57881
- **Root cause:** Verify writes conv state for all draft positions (llama.cpp disabled spec decode on Inkling for this); flat tree buffers hold siblings, not ancestors; SGLang padded verify used scratch row −1 → OOB scatter.
- **Affected ix module:** ix-kv, ix-runtime spec decode
- **Regression test idea:** Forced rejections and branching trees (width ≥2, depth ≥4): conv state and logits after accept/reject = sequential decode bitwise; commit rows in range.
- **Ladder impact:** L2 lossless claim
- **Verified:** yes

## TRAP-62: Short-conv state cannot be trimmed: naive rollback wrong
- **Link:** https://github.com/ml-explore/mlx-lm/pull/2086
- **Root cause:** 192 rolling conv states cannot be rewound like KV; keeping current conv state after KV truncation computes from wrong history.
- **Affected ix module:** ix-kv, ix-runtime (prefix, rollback)
- **Regression test idea:** A+B, roll back to A, run A+C vs fresh A+C bitwise (needs conv snapshots).
- **Ladder impact:** exact
- **Verified:** no (sound inference; MLX statement not found in source)

## TRAP-63: Row-count / batch-shape dependent kernel selection breaks verify/prefix/batch bit equality
- **Link:** https://github.com/vllm-project/vllm/issues/70267 ; https://github.com/vllm-project/vllm/issues/70266 ; https://github.com/vllm-project/vllm/issues/75497 ; https://github.com/ggml-org/llama.cpp/issues/31472 ; https://github.com/sgl-project/sglang/pull/54044 ; https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning
- **Root cause:** Kernels pick tiles/reductions/gemm-vs-gemv by M (repack gemm iff nrows>3; cuBLAS wo_ud rounds differently at 25-31 vs 32 rows; SGLang each batch-dependent gate KL 1.5e-4..5.8e-3; Strata M>1 kernels differ by 0.0068, 10/40 answers matched).
- **Affected ix module:** ix-kernels, ix-plan (length-aware re-planning), ix-spec
- **Regression test idea:** Per kernel variant: row r bitwise equal for M=1..64 and any offset; spec verify == plain decode over 256 tokens; prefix hit == cold; plan switch bit-neutral in exact mode.
- **Ladder impact:** R2 / exact rung
- **Verified:** yes

## TRAP-64: MoE nondeterminism from atomics and token order; routing near-ties amplify
- **Link:** https://github.com/sgl-project/sglang/issues/48150 ; https://github.com/unslothai/llama.cpp/pull/403 ; https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/29
- **Root cause:** Atomic float adds and atomic token ordering vary per run (Marlin runner); 1 vs 4 sequences KLD 0.0034 from top-8 near-ties; oneDNN fp32 matmul nondeterministic (9/12 greedy diffs).
- **Affected ix module:** ix-kernels MoE/reductions, ix-bench
- **Regression test idea:** Same input 20× bitwise; batch twins M=1..8; log router margin; 3× repeat hash gate.
- **Ladder impact:** L1
- **Verified:** yes

## TRAP-65: Vendor GEMM is not a fixed bit reference; MPS returns NaN for some shapes
- **Link:** https://github.com/vllm-project/vllm/pull/75723 ; https://github.com/onatm/rustling/blob/main/docs/internals.md
- **Root cause:** cuBLAS bits vary by build, rows, card; Apple MPS matrix product repeatably returns NaN for half the outputs on some sizes (10,291-token prompt corrupted in its last 2,099 tokens).
- **Affected ix module:** ix-ref test vectors, ix-metal, ix-kernels
- **Regression test idea:** Golden vectors only from ix-ref/f64; vendor GEMM behind debug NaN scan; shape fuzz vs ix-ref; own kernels on C-mode path.
- **Ladder impact:** exact claims
- **Verified:** yes

## TRAP-66: Fused rewrites change rounding; fusions silently stop matching
- **Link:** https://github.com/unslothai/llama.cpp/pull/403 ; https://github.com/ggml-org/llama.cpp/pull/33060 ; https://github.com/ggml-org/llama.cpp/issues/34369
- **Root cause:** Algebraic folds (clip into scale, conv scale into norm eps) KLD 0.0022; fused depth-mix/controller reorder sums KLD 0.002; allocator changes made fusions fall back silently (+300k launches, −10%), depth mix fell to TF32 (#34883). Order-preserving fusions (#414) stay bit-identical.
- **Affected ix module:** ix-tile DSL, ix-kernels, ix-plan
- **Regression test idea:** Exactness label per fusion; bitwise A/B vs unfused C-mode; per-token launch census in CI (e.g. 120 depth_mix, 192 sconv) fails on drift.
- **Ladder impact:** exact vs FAST boundary
- **Verified:** yes

## TRAP-67: Flash-attention accumulation order diverges greedy text
- **Link:** https://github.com/unslothai/llama.cpp/pull/626 ; https://arxiv.org/abs/2603.05451
- **Root cause:** CPU→Metal FA changed summation order: greedy diverged after 284/679 bytes (KLD 0.00158). FA4 uses a degree-3 polynomial exp and conditional rescale (>8.0), not bitwise naive softmax.
- **Affected ix module:** ix-kernels attention, ix-cspec
- **Regression test idea:** Pin online-softmax tile order in cspec; byte-identical greedy over 4K tokens C vs GPU.
- **Ladder impact:** exact rung must specify order
- **Verified:** yes

## TRAP-68: Greedy-token equality is a useless accuracy gate for this checkpoint
- **Link:** https://github.com/sgl-project/sglang/pull/57969 ; https://github.com/sgl-project/sglang/pull/53299 ; https://github.com/sgl-project/sglang/pull/53306 ; https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/53
- **Root cause:** Near ties: repeats differ 0.015 mean abs dlogprob, 400-800/1319 gsm8k items flip between runs, GEMM backend swap 0.175, MXFP8 KV diverges at token ~20; task evals could not tell 1-bit from 8-bit.
- **Affected ix module:** ix-bench, ix-interp
- **Regression test idea:** FAST gates: teacher-forced KL/NLL with CIs plus noise-floor run; exact mode compares bits to C-mode, never SGLang greedy text.
- **Ladder impact:** measurement design
- **Verified:** yes

## TRAP-69: Silent quality regressions between engine builds
- **Link:** https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/discussions/9
- **Root cause:** llama.cpp builds after b12818 degraded output silently, fixed at b12859; caught by eyeballing SVGs.
- **Affected ix module:** ix-bench
- **Regression test idea:** CI golden: teacher-forced logits + per-step hashes; hash change without ladder label fails.
- **Ladder impact:** L1 regression guard
- **Verified:** yes

## TRAP-70: "Lossless" speculative decoding changes greedy output
- **Link:** https://arxiv.org/abs/2601.11580
- **Root cause:** Claim: vLLM greedy outputs/lengths shift with batch size and SD variant (Table 1). Mechanism itself confirmed via vLLM #70267 (see row-count trap).
- **Affected ix module:** ix-runtime, ix-kernels
- **Regression test idea:** 100 prompts, B∈{1,2,8}: temp-0 output with spec = plain decode byte-identical; load-time self-check like TandemEngine.
- **Ladder impact:** exact spec decode
- **Verified:** no (paper claim not located; covered by verified #70267)

## TRAP-71: Captured command graph references transient metadata buffers
- **Link:** https://github.com/sgl-project/sglang/pull/58881
- **Root cause:** init_forward_metadata allocated fresh tensors; graph replay read freed memory (sconv fault on 2nd bucket).
- **Affected ix module:** ix-runtime (Metal ICB/argument tables), ix-kv
- **Regression test idea:** Capture once, replay with different lengths after allocator churn; bitwise = eager; stable metadata addresses.
- **Ladder impact:** crash/garbage
- **Verified:** yes

## TRAP-72: 32-bit offset overflow at long context
- **Link:** https://github.com/sgl-project/sglang/pull/56693 ; https://github.com/vllm-project/vllm/issues/74431 ; https://github.com/ggml-org/llama.cpp/issues/32804 ; https://github.com/TensorLean/TensorLean#correctness-bugs-found-by-tensorlean
- **Root cause:** int32 row stride × token: SGLang sconv wraps at T=349,526 (width 6144); vLLM rel_out tokens×heads×1024 at 32,769 tokens; llama.cpp binbcast assert ~79K; FA2/3/4 offset bugs. Our shapes [E]: width 2304 wraps at T≥932,069; 8600-wide qkvr at T≥249,711 (< 512K target).
- **Affected ix module:** ix-kernels, ix-tile DSL index types, ix-plan, ix-kv
- **Regression test idea:** Synthetic buffers whose last row starts past 2^31 elements; DSL rejects 32-bit index products on buffers >2^31 elements; Lean lemma offset(i) < len.
- **Ladder impact:** correctness at long context
- **Verified:** yes

## TRAP-73: Misaligned vector loads on strided views
- **Link:** https://github.com/sgl-project/sglang/issues/60060
- **Root cause:** bf16x2 loads dispatched on stride(−1)==1 only; odd offset/outer stride views misaligned.
- **Affected ix module:** ix-kernels vector loads, ix-tensor alignment metadata
- **Regression test idea:** Views at offset 1 / stride D+1 bitwise = contiguous, or rejected at plan time.
- **Ladder impact:** UB; Metal may read wrong data silently
- **Verified:** yes

## TRAP-74: Unpadded vocab row stride breaks alignment and multi-row reads
- **Link:** https://github.com/ggml-org/llama.cpp/issues/33228 ; https://github.com/ggml-org/llama.cpp/pull/34150 ; https://github.com/huggingface/transformers/issues/51605
- **Root cause:** Rows strided by 200058×4 B (8 B aligned) assert in Vulkan top_k; reading sliced logits as contiguous for n_outputs>1 picks padding floats; HF gathered with 201024 stride.
- **Affected ix module:** ix-sampler, softcap_unembed, ix-spec verify, ix-interp
- **Regression test idea:** Stride 201024 (64 B aligned), readers use 200058; verify row r = single-token run; batch ≥2 logprobs = independent log_softmax.
- **Ladder impact:** exact multi-row outputs
- **Verified:** yes

## TRAP-75: Padded vocab ids must be −inf and never sampled; draft vs target width
- **Link:** https://github.com/vllm-project/vllm/issues/75376 ; SGLang models/inkling2.py:259-270 @ffc106df
- **Root cause:** LM head 201024 rows, 200058 real; vLLM target trimmed to 200058 while DFlash2 draft 201024 → rejection-sampler assert.
- **Affected ix module:** ix-sampler, ix-spec
- **Regression test idea:** 1e6 samples at T=1 all < 200058; sampler/verifier take explicit real-vocab length.
- **Ladder impact:** exact
- **Verified:** yes

## TRAP-76: Threadgroup memory sized by routed-id count; hard-coded threadgroup size
- **Link:** https://github.com/sgl-project/sglang/issues/53439 ; https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/28
- **Root cause:** route_metadata ~36 B/id smem overflows above 5,009 ids; MTPLX used threadgroup 800 > pipeline max 704 on M1/M2 Max.
- **Affected ix module:** ix-kernels, ix-metal, ix-plan
- **Regression test idea:** Static check: TG memory at plan max chunk ≤ 32 KiB; chosen TG size ≤ pipeline.maxTotalThreadsPerThreadgroup; fuzz chunk 1..max.
- **Ladder impact:** crash at specific lengths
- **Verified:** yes

## TRAP-77: Short-K / odd-K float matmuls fall into the wrong GEMM path
- **Link:** https://github.com/ggml-org/llama.cpp/issues/32732 ; https://github.com/ggml-org/llama.cpp/issues/33444 ; https://github.com/ggml-org/llama.cpp/pull/32855
- **Root cause:** Depth-mix K = 3, 11-13 (odd), rel K=16: hipBLAS has no kernel (crash), Hexagon spends 89.8% on these, operand order cost 14-37% prefill.
- **Affected ix module:** ix-kernels attnres_mix, relbias
- **Regression test idea:** Dedicated kernels K∈1..64; property test K∈1..13,16 vs scalar reference.
- **Ladder impact:** perf; crash on some backends
- **Verified:** yes

## TRAP-78: Stacked 3-source QKVR GEMM wastes 2/3 of FLOPs
- **Link:** https://github.com/sgl-project/sglang/pull/59243 ; https://github.com/sgl-project/sglang/pull/56630
- **Root cause:** 28 M=3 visits per token; stacked [3M×H] GEMM discards 2/3; slicing is bitwise exact.
- **Affected ix module:** ix-kernels, ix-model
- **Regression test idea:** FLOP counter per visit type; sliced vs stacked bitwise.
- **Ladder impact:** perf only
- **Verified:** yes

## TRAP-79: Tokenizer must honour ignore_merges=true
- **Link:** https://github.com/ggml-org/llama.cpp/issues/32798 ; https://github.com/ggml-org/llama.cpp/pull/32799
- **Root cause:** 337 vocab entries unreachable by merges; "def f(*args, **kwargs):" 12 vs 10 tokens.
- **Affected ix module:** ix-tokenizer
- **Regression test idea:** Expect [1719,149983,7,9,70747,11,197033,87550,8,25]; every vocab string encodes to its own single id.
- **Ladder impact:** exact input identity
- **Verified:** yes

## TRAP-80: No BOS, no chat tokens for Base; Base EOS 199999
- **Link:** https://github.com/thinking-machines-lab/tinker-cookbook/blob/b5432cbdc486b0e5615905331cdb80f0fabdb369/tinker_cookbook/tokenizer_utils.py ; https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/resolve/main/generation_config.json
- **Root cause:** Base pretrained without BOS; only <|endoftext|> seen; instruct eos 200006 copied into Base never stops or stops elsewhere.
- **Affected ix module:** ix-tokenizer, ix-runtime sampler, ix-serve
- **Regression test idea:** Raw text gets no BOS; stop set from Base generation_config (199999), 200006 does not stop; lint special tokens other than 199999 in Base prompts.
- **Ladder impact:** distribution correctness
- **Verified:** yes

## TRAP-81: Streaming detokenizer drops first token's leading space
- **Link:** https://github.com/ml-explore/mlx-lm/issues/2093
- **Root cause:** MLX BPEStreamingDetokenizer strips it; Base code completions 1/10 raw vs 10/10 restored.
- **Affected ix module:** ix-tokenizer, ix-cli
- **Regression test idea:** Streamed concat = one-shot decode for continuations starting with space/newline/indent.
- **Ladder impact:** eval scores only
- **Verified:** yes

## TRAP-82: Silent CPU fallback while reporting full GPU offload
- **Link:** https://github.com/ggml-org/llama.cpp/issues/33369 ; https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/19 ; https://github.com/ggml-org/llama.cpp/pull/32808 ; https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/26
- **Root cause:** Metal supports_op false for NVFP4 MUL_MAT_ID and FLASH_ATTN_EXT with bias (ggml-metal-device.m L1880-1883): experts (6.2-11.1 GiB) and attention on CPU, 98 splits, "offloaded 49/49"; vLLM sm_100-only kernels gave garbage routing on Ampere.
- **Affected ix module:** ix-plan, ix-metal, ix-bench B2
- **Regression test idea:** Fail plan if any op lacks a GPU kernel or a tensor's residency differs from plan; startup per-unit byte report; bench records device per op; tok/s at depth 8192 vs 0 ratio gate.
- **Ladder impact:** perf (correctness on vLLM case)
- **Verified:** yes (core; #33369 "4-11 GB/5-13×" numbers not supported)

## TRAP-83: NaN/garbage logits sampled as token 0 or surface as grammar errors
- **Link:** https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/33 ; https://github.com/unslothai/unsloth/issues/19013 ; https://github.com/ggml-org/llama.cpp/issues/32818
- **Root cause:** Vulkan coopmat / V100 NaN logits → argmax id 0 ("!!!!"); "?" first token surfaced as "Unexpected empty grammar stack".
- **Affected ix module:** ix-sampler, ix-debug, ix-server
- **Regression test idea:** Finite check on logits and residual per visit; abort with visit/op of first non-finite value; log raw ids per step.
- **Ladder impact:** debuggability
- **Verified:** yes

## TRAP-84: Small per-token ops placed on CPU by graph order
- **Link:** https://github.com/ggml-org/llama.cpp/pull/33186
- **Root cause:** Expanding tau before the embedding put 6 ops/token in the CPU split since #33060 (GB10 gains after fix +22.9%/+26.1%).
- **Affected ix module:** ix-runtime scheduler
- **Regression test idea:** Assert every per-token decode op except sampling runs on the GPU queue.
- **Ladder impact:** perf only
- **Verified:** yes (mechanism; reader's 12-23% figure wrong)

## TRAP-85: Thousands of tiny dispatches; encode and barrier overhead dominate
- **Link:** https://github.com/ggml-org/llama.cpp/pull/32947 ; https://github.com/ggml-org/llama.cpp/pull/33060 ; https://github.com/sgl-project/sglang/pull/56012 ; https://github.com/macinfer/macinfer/blob/main/docs/adr/ADR-069-inkling-2-mini-decode-on-the-gpu.md
- **Root cause:** ~7k ggml nodes/token; Metal encoded 90% after committing 10% (ms idle/token); fusion 5745→2584 launches +28-31% tg; Strata 925→651 barrier groups at ~5.6 us; MacInfer idle 14/40 ms across 49 CBs; SGLang controller chain 824→447 us (Small).
- **Affected ix module:** ix-metal, ix-plan, ix-kernels, ix-hwmodel
- **Regression test idea:** Dispatches, barrier groups and CBs per token as tracked metrics; GPU idle gaps via counters; fusions bitwise or logit-gated.
- **Ladder impact:** perf only
- **Verified:** yes

## TRAP-86: Verify kernels that re-read weights per row; static draft length on MoE
- **Link:** https://github.com/onatm/rustling/blob/main/docs/internals.md ; https://arxiv.org/abs/2506.20675 ; https://github.com/unslothai/unsloth/issues/21204
- **Root cause:** rustling batch token costs 0.62-0.66 of a lone token; fixed K up to 1.5× slower on MoE; drafter memory (~550 MiB) pushed target experts off-device (15 vs 17.5 t/s).
- **Affected ix module:** ix-kernels, ix-plan, ix-spec
- **Regression test idea:** Each expert tile read once per verify step for 1..17 rows; spec decode ≤5% slower on low-acceptance prose; draft only if working set stays resident.
- **Ladder impact:** perf only
- **Verified:** yes

## TRAP-87: Greedy drafting with a sampled target wastes acceptance
- **Link:** https://runtimenotes.com/blog/getting-101-tok-s-from-inkling-2-mini-in-vllm-on-one-gb10/
- **Root cause:** Point-mass draft in rejection sampler is correct but accepts 14-20% fewer tokens.
- **Affected ix module:** ix-runtime sampler
- **Regression test idea:** Chi-square test of accepted-token distribution; acceptance with probabilistic vs greedy drafting.
- **Ladder impact:** perf if math right
- **Verified:** yes

## TRAP-88: Pass-count override or visit/slot confusion invalidates drafter taps and captures
- **Link:** https://github.com/TandemLLM/TandemEngine/blob/main/docs/inkling-2-mini.md ; https://github.com/vllm-project/vllm/pull/71067 ; https://github.com/ggml-org/llama.cpp/pull/33049 ; https://github.com/vllm-project/vllm/pull/70442
- **Root cause:** DSpark/DFlash2 tap visits [5,23,41,48] (48 = final norm); +1 shift dropped acceptance 3.84→3.14; slot indexing gave 5/5,615; drafter sharing embed.weight without embed_norm (row norm ~48) had 0% acceptance.
- **Affected ix module:** ix-interp site ids, ix-spec
- **Regression test idea:** Site-id table visit→(layer, pass); taps valid with last = 48 else disable drafter; every embed consumer goes through E1 RMSNorm.
- **Ladder impact:** interp/spec correctness
- **Verified:** yes

## TRAP-89: Pipeline recompilation per new prompt length
- **Link:** https://runtimenotes.com/blog/getting-101-tok-s-from-inkling-2-mini-in-vllm-on-one-gb10/
- **Root cause:** Token count as compile-time constant recompiled kernels per new length (median TTFT stall 2.3 s).
- **Affected ix module:** ix-plan, ix-metal
- **Regression test idea:** 50 random prompt lengths after warmup create no new pipeline state (shape buckets).
- **Ladder impact:** perf
- **Verified:** yes

## TRAP-90: Metal object leak without autorelease pools on worker threads
- **Link:** https://github.com/onatm/rustling/blob/main/docs/internals.md
- **Root cause:** Objects from Metal calls never freed on threads without a pool: 13 GB vs 5.1 GB after fix.
- **Affected ix module:** ix-metal
- **Regression test idea:** Soak 1,000 decode steps + 20 8K prefills; RSS slope ~0 after warmup.
- **Ladder impact:** stability
- **Verified:** yes

## TRAP-91: Metal compiles with fast math by default; safe still contracts
- **Link:** https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
- **Root cause:** -fmetal-math-mode and -fmetal-math-fp32-functions default to fast (MSL §1.6.3); safe sets contract on. A local probe (spec/05) saw mul+add contracted to FMA in safe/relaxed/fast mathMode.
- **Affected ix module:** ix-metal pipeline options, ix-numerics cspec
- **Regression test idea:** CI asserts every pipeline uses safe + precise + -ffp-contract=off; crafted (x+2^52)−2^52, x/0, NaN, a·b+c tests bitwise vs C-mode.
- **Ladder impact:** L1 impossible without it
- **Verified:** yes

## TRAP-92: Fast-math tanh is (t−1)/(t+1) with t = exp(2x)
- **Link:** https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
- **Root cause:** Large |x| gives inf/inf = NaN [E inferred, not tested]; affects softcaps 4tanh(g/4), 25tanh(u/25), 30tanh(z/30), controller tanh.
- **Affected ix module:** ix-kernels softcap_unembed, experts, controller
- **Regression test idea:** tanh at ±20, ±44.5, ±100, ±1e4, inf in fast vs precise; no NaN; exact cspec result.
- **Ladder impact:** L1 and L3
- **Verified:** yes

## TRAP-93: Denormal behaviour and rounding mode are not guaranteed by MSL
- **Link:** https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
- **Root cause:** Feature tables list fp32 denormals only for Apple11; MSL §8.1/8.5 allow flush with undefined zero sign; §8.2 allows RTZ or RTE. (A local spec/05 probe reports denormals preserved — pin by test.)
- **Affected ix module:** ix-ref C-mode, ix-numerics, rmsnorm/l2clip/softmax
- **Regression test idea:** 1e-40 inputs, underflowing products, −0, tie cases: Metal bits vs C-mode with FTZ switch.
- **Ladder impact:** L1 rests on measured behaviour
- **Verified:** yes

## TRAP-94: Half accumulator in simdgroup_matrix accumulates in fp16
- **Link:** https://github.com/v-code01/silent-fp16
- **Root cause:** simdgroup_multiply_accumulate uses one T; all-half kernels plateau at 2048 (~5 mantissa bits at K=65536, base M4).
- **Affected ix module:** ix-kernels (every MMA tile)
- **Regression test idea:** Ones-staircase dot at K=8192 = 8192 through every variant; lint accumulators are simdgroup_float8x8.
- **Ladder impact:** accuracy collapse at large K
- **Verified:** yes

## TRAP-95: fp32 MMA reordering across batch shapes breaks exact spec decode over 48 visits
- **Link:** https://github.com/saurabhghatnekar/metal-megakernel/issues/4
- **Root cause:** [unverified, M2 Max] summation order differs at verify T=2..8 vs T=1; 2/16 runs diverged.
- **Affected ix module:** ix-kernels, ix-runtime spec, R2
- **Regression test idea:** Same token at B=1 and in verify T=2..8 bitwise at all 48 visits; greedy spec = no-spec over 10k tokens.
- **Ladder impact:** L1 batch invariance
- **Verified:** yes

## TRAP-96: Metal 4.1 / MPP traps on M4
- **Link:** https://arxiv.org/pdf/2606.12765
- **Root cause:** 4.1 (fp8/fp4 MPP) needs Xcode 27 + macOS 27 ([M] Xcode 26.6 rejects -std=metal4.1); fp8 matmul2d emulated (0.94× fp16); tensor_inline needs 128 B inner stride; slice() does not offset reads (only tile (0,0) correct).
- **Affected ix module:** ix-metal, ix-kernels, ix-plan
- **Regression test idea:** Build-time probe of max -std; planner forbids fp8 MPP on Apple9; MPP GEMM with nonzero tile origins and odd K bitwise vs simdgroup kernel.
- **Ladder impact:** L3 correctness for MPP paths
- **Verified:** yes

## TRAP-97: No compute forward-progress guarantee on Apple9
- **Link:** https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
- **Root cause:** Listed only for Apple11; inter-threadgroup spin-waits may never be scheduled.
- **Affected ix module:** ix-kernels persistent/megakernels
- **Regression test idea:** Stress inter-threadgroup sync with grid > resident capacity under display load; prefer barrier/encoder boundaries.
- **Ladder impact:** liveness
- **Verified:** yes

## TRAP-98: GPU watchdog kills long command buffers; repeated kills revoke the device
- **Link:** https://github.com/ml-explore/mlx/issues/3267 ; https://github.com/JuliaGPU/Metal.jl/pull/1098 ; https://github.com/jundot/omlx/issues/3706
- **Root cause:** ImpactingInteractivity fires while display active; event waits abort ~5 s (M1); macOS 27 second Metal process → SubmissionsIgnored.
- **Affected ix module:** ix-metal, ix-runtime (chunked prefill), ix-plan
- **Regression test idea:** P-WD display on/off; chunk CBs under measured cap with 4× margin; fault-inject timeout, re-create queue or exit cleanly; record AGX_RELAX_CDM_CTXSTORE_TIMEOUT.
- **Ladder impact:** availability; half-written KV
- **Verified:** yes

## TRAP-99: Metal 4 resources untracked; MTL4 CBs do not retain resources
- **Link:** https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api ; https://github.com/Bakalala/metal-arena
- **Root cause:** Hazards need explicit barriers; MLX analogue: undeclared output let a later matmul read stale logits.
- **Affected ix module:** ix-metal, ix-model
- **Regression test idea:** Randomized barrier-deletion test must fail the race test; Metal API + shader validation in CI; typestate resource lifetime until completion.
- **Ladder impact:** L1/L3 races
- **Verified:** no (Apple doc not opened by verifier; MLX half confirmed)

## TRAP-100: Relying on serial-encoder hazard tracking with zero barriers
- **Link:** https://huggingface.co/blog/reflexivity/fast-inkling-2-mini-1m-context-on-metal-and-cuda
- **Root cause:** rflx-infer claims +37.8% on M4 Max with zero barriers; correctness depends on tracking every resource (untracked heaps/argument buffers race).
- **Affected ix module:** ix-metal
- **Regression test idea:** No-barrier vs explicit-barrier plans on 1000 prompts give identical per-step logits under validation.
- **Ladder impact:** L1 if tracked
- **Verified:** yes (claim exists; race risk is reasoning)

## TRAP-101: GPU clock bimodality makes short benchmarks and B=1 decode noisy; shared machine contaminates
- **Link:** https://arxiv.org/pdf/2606.12765 ; https://github.com/sady4850/metal-cost-probe
- **Root cause:** 512³ splits 4.65 vs 6.5 TFLOP/s by clock state; GPU lowers clock under light load; [M] this Mac sat at GPUPH P15, ~8.9 W from other agents.
- **Affected ix module:** ix-hwmodel, ix-bench, ix-search, ix-monitor
- **Regression test idea:** Record IOReport GPU frequency, ≥30 reps with bootstrap CI; pre-flight idle check, abort/tag contaminated runs.
- **Ladder impact:** plan quality
- **Verified:** yes

## TRAP-102: SME is one unit per cluster; libraries silently fall back to NEON
- **Link:** https://github.com/ggml-org/llama.cpp/issues/26547 ; https://arxiv.org/pdf/2409.18779
- **Root cause:** Threads in one cluster contend; KleidiAI hard-caps SME threads by brand string and falls back to NEON with no log.
- **Affected ix module:** ix-ref/ix-runtime CPU co-exec, ix-hwmodel
- **Regression test idea:** Pin one SME thread per cluster; log actual instruction path.
- **Ladder impact:** perf
- **Verified:** yes

## TRAP-103: objc2-metal 0.3.2 predates OS 26.4 Metal additions
- **Link:** https://docs.rs/objc2-metal/0.3.2/objc2_metal/struct.MTLTensorDataType.html
- **Root cause:** Generated from 2025-10 SDK: no int4/uint4 MTLTensorDataType; Xcode 27 regeneration only on unreleased main; most APIs unsafe.
- **Affected ix module:** ix-metal
- **Regression test idea:** Compile probe lists every MTL4/MTLTensor symbol used; pin git rev if needed.
- **Ladder impact:** plumbing
- **Verified:** yes

## TRAP-104: Per-dispatch GPU timestamps unavailable; profiling schedule ≠ shipped schedule
- **Link:** local [M] /private/tmp/claude-501/s/418748911588/scratchpad/prv/probe_out.txt
- **Root cause:** Only stage-boundary counter sampling; per-kernel timing needs encoder splits that change the fused schedule.
- **Affected ix module:** ix-metal, ix-trace, ix-bench
- **Regression test idea:** Assert supportsCounterSampling before use; report overhead of profiled vs unprofiled end-to-end time.
- **Ladder impact:** none on outputs
- **Verified:** yes

## TRAP-105: IOReport bandwidth/energy pitfalls (AMC dropped, PMP bins, AGX saturation, units, macOS 27 gate)
- **Link:** local [M] /private/tmp/claude-501/s/418748911588/scratchpad/prv/ ; https://github.com/metaspartan/mactop/blob/HEAD/internal/app/ioreport.m ; https://github.com/k06a/macpow/blob/HEAD/README.md
- **Root cause:** AMC Stats silently dropped from merged subscriptions (NULL alone); PMP AMCC bins 32 GB/s wide with bucket 0 as underflow; AGX per-agent histograms top out at 32 GB/s; PMGR mJ vs AGX nJ; macOS 27 freezes Energy Model for unentitled callers.
- **Affected ix module:** ix-monitor, ix-hwmodel, ix-bench (joules/token)
- **Regression test idea:** Per-group subscription at startup with source recorded; idle average <5 GB/s with bucket 0 = 0; known-byte memcpy check; unit converter via IOReportChannelGetUnitLabel; zero deltas while active → "unavailable", not 0.
- **Ladder impact:** none on outputs
- **Verified:** yes

## TRAP-106: ANE accumulator overflows to +inf at 32768
- **Link:** https://751k.github.io/Apple-Neural-Engine-Microarchitecture-Study-M6/en/ ; https://arxiv.org/abs/2606.22283
- **Root cause:** M4 Q15.16 fixed-point accumulator; an interior partial ≥32768 becomes inf irreversibly.
- **Affected ix module:** ix-numerics, ix-apple-private
- **Regression test idea:** 1x1 conv sums 32760 / 32768 / 16384+16384−16384 → finite/inf/inf; plan validator rejects ANE placement when reference |partial| bound ≥2^15.
- **Ladder impact:** ANE ops L2/L4 only
- **Verified:** yes

## TRAP-107: Weight-only int8 gives no ANE compute speedup; only W8A8 does
- **Link:** https://github.com/maderix/ANE
- **Root cause:** constexpr dequant to fp16 before multiply saves bytes only; W8A8 1.88× but adds error.
- **Affected ix module:** ix-hwmodel, ix-plan
- **Regression test idea:** Cost model: weight-only int8 = fp16 compute, half bytes; W8A8 flagged L4.
- **Ladder impact:** L4
- **Verified:** yes

## TRAP-108: "32 MB ANE SRAM" is wrong; plan around 2 MiB per operand
- **Link:** https://751k.github.io/Apple-Neural-Engine-Microarchitecture-Study-M6/en/
- **Root cause:** HAL 0x1b8 = 2 MiB; larger operands tiled and streamed; 32 MB inferred from a matmul slowdown and copied by Orion/ane-infer.
- **Affected ix module:** ix-hwmodel, ix-apple-private
- **Regression test idea:** Sweep weight operand 1-8 MiB; knee at 2 MiB in the cost table for h16g.
- **Ladder impact:** perf
- **Verified:** yes

## TRAP-109: SDPA attn_mask silently ignored on the private ANE path
- **Link:** https://github.com/maderix/ANE
- **Root cause:** Causal attention becomes bidirectional; SWA windows, sinks, tau would be wrong.
- **Affected ix module:** ix-apple-private, ix-kernels
- **Regression test idea:** Masked SDPA on ANE vs CPU on a sequence with differing future tokens; mandatory explicit mask-add + softmax decomposition.
- **Ladder impact:** gate: silent wrong result
- **Verified:** yes

## TRAP-110: ANE compile-cache key collisions fake "invalid model" errors
- **Link:** https://github.com/maderix/ANE/issues/56
- **Root cause:** Bundles keyed by MIL text/weights/options hash; template variants collide → Code=10 verifyBundleAtPath.
- **Affected ix module:** ix-apple-private, ix-plan
- **Regression test idea:** N variants differing only in weights get distinct hexStringIdentifier; bake ids into names/constants.
- **Ladder impact:** capability probe false negatives
- **Verified:** yes

## TRAP-111: ANE reload after patching weights may keep old weights
- **Link:** https://github.com/maderix/ANE/blob/main/training/m5result.md ; https://arxiv.org/abs/2603.06728
- **Root cause:** Orion: reload updates weights (M4 Max); maderix M5 macOS 26.3: output identical after overwrite + reload.
- **Affected ix module:** ix-apple-private, ix-weights
- **Regression test idea:** Startup canary whose output differs between old and new weights after any swap path.
- **Ladder impact:** breaks every level if stale
- **Verified:** yes

## TRAP-112: Top-k / router on ANE: RCAS failure or 170-200× slower; dynamic gather has no path
- **Link:** https://751k.github.io/Apple-Neural-Engine-Microarchitecture-Study-M6/en/
- **Root cause:** h16g fails RCAS for topk; Core ML still places it, segment slower than CPU (8.00 vs 6.23 ms).
- **Affected ix module:** ix-plan, ix-apple-private
- **Regression test idea:** Validator forbids topk/argsort/dynamic gather/int32 in ANE segments; Core ML MoE block split before router.
- **Ladder impact:** perf
- **Verified:** yes

## TRAP-113: Vocab-size projections exceed ANE dimension limits
- **Link:** https://751k.github.io/Apple-Neural-Engine-Microarchitecture-Study-M6/en/ ; https://arxiv.org/abs/2603.06728
- **Root cause:** Inner dim ≤32768, any dim ≤65536 on M4; vocab 201024; Orion 32000-channel classifier rejected.
- **Affected ix module:** ix-interp, ix-apple-private
- **Regression test idea:** Unembed lowering splits vocab into ≤32768 chunks; top-k ids vs reference logit lens.
- **Ladder impact:** lens on ANE is L4
- **Verified:** yes

## TRAP-114: Per-process ANE compile and program caps
- **Link:** https://github.com/maderix/ANE ; https://arxiv.org/abs/2606.22283
- **Root cause:** ~119 compiles before silent failure; ~128 loaded programs ("GetANEFModel: must re-compile").
- **Affected ix module:** ix-plan, ix-apple-private
- **Regression test idea:** Compile/load 200 tiny programs; find cap; plan budget below it.
- **Ladder impact:** availability
- **Verified:** yes

## TRAP-115: Synchronous ANE calls leave the engine idle ~384 us per call
- **Link:** https://751k.github.io/Apple-Neural-Engine-Microarchitecture-Study-M6/en/
- **Root cause:** ~30 us submit + 130-325 us completion; next request never submitted early; busy ≤77% for 1.3 ms tasks.
- **Affected ix module:** ix-runtime, ix-hwmodel
- **Regression test idea:** IOReport ANE busy fraction sync vs pipelined; cost model includes idle gap.
- **Ladder impact:** perf
- **Verified:** yes

## TRAP-116: Lens/hook/steering/patching on the wrong state
- **Link:** https://nnsight.net/blog/2026/11/20/opening-the-box-of-inkling-2-mini-using-nnsight-ndif/
- **Root cause:** layers[i].output is only the active 6-layer block sum; only final_input(blocks,out) reproduces final logits (1.00 on 100 CounterFact). Steering one block is rotated away by per-source RMSNorm. State lives in active block, completed blocks, messages and the previous-pass bank.
- **Affected ix module:** ix-interp (sites, HookIR, patch/cone recompute)
- **Regression test idea:** Mixed final state at visit 47 reproduces production logits bitwise; lens API requires an explicit site enum; full-state patch at visit 36 reproduces clean logits, layer-output patch does not.
- **Ladder impact:** none for inference; wrong conclusions
- **Verified:** yes

## TRAP-117: Decomposition must use post-sconv sublayer outputs
- **Link:** SGLang models/inkling2.py:166,206 @ffc106df
- **Root cause:** Residual adds attn_sconv(attention) and mlp_sconv(moe); Goodfire o_w never mentions sconv.
- **Affected ix module:** ix-interp decomposition
- **Regression test idea:** Σ c_w + c_ρ = x' to rounding with post-sconv o_w; pre-sconv leaves large residual [E].
- **Ladder impact:** decomposition exactness
- **Verified:** yes

## TRAP-118: Massive outlier coordinate 2027
- **Link:** https://www.goodfire.com/research/interpreting-inkling-2-mini
- **Root cause:** d2027 mean +32.4 RMS units (46% of squared norm); narrow storage or per-tensor activation scales would crush other coordinates [E].
- **Affected ix module:** ix-kernels residual storage, ix-interp monitor
- **Regression test idea:** Monitor |x[2027]|/RMS per visit; block sums ≥ bf16, activation outer scales per token.
- **Ladder impact:** lossy rungs
- **Verified:** yes

## TRAP-119: bf16-rounded logits and attention in the HF reference
- **Link:** https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/models/inkling2/modeling_inkling2.py#L1599-L1600
- **Root cause:** lm_head(h).float() rounds GEMM output to bf16 before softcap; eager attention casts probabilities to bf16; HF vs SGLang compared at atol 1.5.
- **Affected ix module:** ix-ref, ix-interp, ix-bench
- **Regression test idea:** f32 unembed vs f64 within 1e-5 rel; HF comparisons use ≥ bf16-ulp band, never golden.
- **Ladder impact:** HF is "other engine" rung
- **Verified:** yes

## TRAP-120: MLX is not an exact oracle
- **Link:** https://github.com/ml-explore/mlx-lm/pull/2086
- **Root cause:** vs streamed FP32 transformers reference: top-1 497/505, max row error 5.316 (half Q/K/V/P and bf16 decode mask claimed, not checked in code).
- **Affected ix module:** ix-bench B2, ix-ref tests
- **Regression test idea:** Use MLX only as tolerance band (top-1, KL); record version/commit.
- **Ladder impact:** methodology
- **Verified:** yes

## TRAP-121: Casting activations to a quantized weight storage dtype in controllers
- **Link:** https://github.com/huggingface/transformers/issues/51195 ; https://github.com/huggingface/transformers/pull/51740
- **Root cause:** x.to(down_proj.weight.dtype) under bnb 4-bit casts to uint8: loss 1.357 → 4.748.
- **Affected ix module:** ix-model controllers, ix-search lossy knobs
- **Regression test idea:** With any quantized-controller knob, controller input/accumulator types are float; keep/gain never saturate layer-wide.
- **Ladder impact:** controllers out of lossy quant by default
- **Verified:** yes

## TRAP-122: MPS load segfault copying packed U8/F8 expert tensors; bf16 model over working set
- **Link:** https://github.com/huggingface/transformers/issues/51464
- **Root cause:** transformers 5.24.0 / torch 2.14.1 _materialize_copy segfault [unverified, reporter could not reproduce]; ~46-50 GiB bf16 vs 51.84 GiB Metal budget [E].
- **Affected ix module:** ix-weights, ix-metal
- **Regression test idea:** mmap safetensors, wrap expert banks as no-copy MTLBuffers byte-identical; peak RSS <25 GB.
- **Ladder impact:** feasibility
- **Verified:** yes (issue content; crash itself unverified)

## TRAP-123: Anneal receipts certify x86_64-linux MIR, not the aarch64-apple-darwin binary
- **Link:** https://github.com/google/anneal/blob/main/docs/alpha.md ; https://github.com/google/anneal/issues/988
- **Root cause:** Alpha admits only x86_64-unknown-linux-gnu; capture refuses aarch64-apple-darwin.
- **Affected ix module:** ix-kv, ix-weights, ix verify
- **Regression test idea:** Verified functions cfg-free, in a no-deps crate; differential test on aarch64 vs Lean spec vectors.
- **Ladder impact:** "proved" rung overstated otherwise
- **Verified:** yes

## TRAP-124: Anneal capture refuses common idioms (Ord::min/max, 2-variant enums on newer nightlies, Result)
- **Link:** https://github.com/google/anneal/issues/423 ; https://github.com/google/anneal/issues/1017 ; https://github.com/google/anneal/issues/892
- **Root cause:** Default trait methods unresolved; 2-variant enum tags as Primitive::Bool on nightlies newer than the pin.
- **Affected ix module:** ix-kv, ix-weights Anneal targets
- **Regression test idea:** CI lint: no .min/.max/cmp::max, no 2-variant enums/Result, no ?, no derives in the verified crate; capture in VM on every change.
- **Ladder impact:** fail closed
- **Verified:** yes

## TRAP-125: macOS realpath accepts "regular_file/" and "regular_file/."
- **Link:** https://github.com/google/anneal/issues/988
- **Root cause:** Darwin libc does not check that trailing "/" resolves to a directory; Linux gives ENOTDIR.
- **Affected ix module:** ix-weights path resolution, ix-cli
- **Regression test idea:** Opening "model.safetensors/" must fail on macOS; explicit is_dir/is_file after canonicalize.
- **Ladder impact:** path confusion
- **Verified:** yes

## TRAP-126: FloatLib native Half/BFloat16 arithmetic is tested, not proved
- **Link:** https://github.com/lean-dojo/FloatLib
- **Root cause:** Native 16-bit carriers compute in host binary32 and round; tested against software models only.
- **Affected ix module:** lean/spec Bits instance, ix-numerics
- **Regression test idea:** Build Bits only on the software model; #print axioms gate.
- **Ladder impact:** proved → tested if wrong carrier used
- **Verified:** yes

## TRAP-127: Grouped GEMM partial last M-block writes into the next group
- **Link:** https://github.com/deepseek-ai/DeepGEMM/issues/514
- **Root cause:** Masked grouped GEMM stores a full block when M not multiple of BLOCK_M; races with next group.
- **Affected ix module:** ix-kernels MoE grouped GEMM
- **Regression test idea:** Per-expert token counts 1, BLOCK_M±1 with adjacent experts; poisoned buffers; slices vs ix-ref.
- **Ladder impact:** R2 violation
- **Verified:** yes

