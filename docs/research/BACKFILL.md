# Research backfill (2026-12-21)

Integrates 14 reader families and the verifier verdicts. Gap statuses in spec/13-research-gaps.md count only verifier-confirmed findings; rejected or unchecked claims are marked "claimed, not confirmed" there and listed in docs/research/unconfirmed-corrections.md.

## Counts

| Item | Count |
|---|---|
| Gaps closed | 11 (ANE-07, GPU-11, MOD-06, MOD-08, GF-01, GF-02, VER-02, PRV-01, SRC-01, COM-01, COM-05) |
| Gaps partial | 47 |
| Gaps open | 13 (CPU-04, SME-03, GPU-02, CO-02, MOD-10, VER-04, VER-05, PERF-02, DAT-02, REV-01, INF-01, INF-02, INF-03) |
| New gaps (GAP-NEW-01..57) | 57 (P0 10, P1 27, P2 15, P3 5) |
| Trap cards (docs/research/traps.md) | 127 deduplicated (122 verified, 5 not) |
| Confirmed spec corrections applied | 50 (spec/13: 25 incl. section O; spec/08: 5; refmath: 5; spec/02: 3; spec/03: 3; spec/04: 3; spec/07: 2; spec/01: 1; spec/05: 1; spec/06: 1; PLAN_FINAL D11: 1) |
| Spec corrections left unapplied | 0 whole corrections; 9 sub-details and 19 wrong/unsupported reader claims listed in unconfirmed-corrections.md |

Note: spec/05 and spec/01 were rewritten by another agent during this run (new [M] rows from probes/results/). The spec/05 wired-cap row already carried the 81% figure; spec/05 [M] rows conflict with some reader findings (denormals, bf16 MMA type); see unconfirmed-corrections.md. probes/results/*.md were not part of this integration and were not verified here.

## Coverage per family (what was read)

| Family | Read | Not read / limits | Notes |
|---|---|---|---|
| llamacpp-issues | all 65 Inkling issues + comments (gh search --limit 300, no cap hit), 46 PR bodies | ~120 PR bodies (titles only), review threads, Discussions, forks | docs/research/notes/llamacpp-issues.md |
| llamacpp-prs | 85 Inkling PRs (bodies, comments, reviews); master @7eac9b58 inkling2.cpp, inkling2-loop.cpp, conversion/inkling2.py, Metal FA guard, NVFP4 dequant; Base config, bartowski/jan1k Base GGUF cards | PR diffs line by line; ~98 hits by title | notes/llamacpp-prs.md |
| vllm | 74 threads in full; main @8cd19a63 inkling2 sources (loop, nvfp4, mxfp8, moe, sconv, configs) | PR search capped at 300, follow-ups 403 | notes/vllm.md |
| sglang | 178 threads (tracking #31359, PR #51926 + ~100 numerics/KV/determinism/perf threads in full) | PRs beyond 300 cap; fix PRs #46577, #51182 | notes/sglang.md |
| transformers | inkling2_loop modular/config, inkling2 modeling text path, loader dequant/merge, 10 issues + 23 PRs; release v5.23-v5.27.1 check | hub kernels, vision, PR diffs | notes/transformers.md |
| mac-ports | mlx-lm #2086 full diff/comments, MacInfer ADRs 066/067/069/075/079/080, alexpospekhov, Strata/chrispatil, HF #98/#99/#100, Base MLX cards | several ADRs, Strata source, alexpospekhov blog | notes/mac-ports.md |
| hf-discussions | 189 threads across 5 repos (unchecked count), rflx blog, alexpospekhov blog, Max-ng card; cross-check vs SGLang ffc106df | SculptAttention, forensics repo, Mjolnir | notes/hf-discussions.md |
| unsloth-ggml | 46 HF discussions, docs page, READMEs, ~20 GitHub issues, 14 fork PRs, inkling2.py | code search 403, Base GGUF headers | notes/unsloth-ggml.md |
| verification | Anneal README, alpha.md, PROFILE_CARD, 12 open defect issues + others, PR #971; FloatLib/TorchLean/TensorLean/VeriTile/Hesper/VerifiedGPU clones; Verus/Kani/Aeneas/Creusot releases | no install/build | notes/verification.md |
| tml-primary | Goodfire post + appendix + 9 figures; TML news/model cards/4-bit blog; tinker-cookbook @b5432cbd; HF + nnsight blogs; Goodfire orgs | TML tech report (none found), Tinker subpages | notes/tml-primary.md |
| ane | Bryngelson book (targeted), Orion, ANEForge, maderix README/issues, 751K study, ane-infer, hollance docs; ioreg [M] | Substack tables, ANEForge/Orion repos | notes/ane.md |
| gpu-cpu-hw | MSL 4.1 spec, Feature Set Tables, Rigel, Hello SME, Demystify SME, SMEPilot, objc2-metal docs, watchdog threads; device query [M] | no benchmarks, Arm ARM EBF16 | notes/gpu-cpu-hw.md |
| private-apis | dyld_info inventory, ObjC dump, IOReport enumeration + 0.5 s sample [M], Metal counter sets [M], macmon/mactop/macpow/actop, applegpu, Asahi | sudo paths, ANE compile/eval | notes/private-apis.md |
| papers-community | 20 arXiv papers (targeted), TML blogs, HN, ~16 X posts, rustling, TandemEngine, goethe, runtimenotes, cfc87 | Reddit (blocked), HF Spaces, TML 4-bit article | notes/papers-community.md |

## Ten most important findings

1. Training used quantized expert forwards (NVFP4 with Four Over Six per-token activation scales, last 1/6 layers MXFP8, pretraining through RL), so W4A4/W8A8 fake-quant is the "as trained" exact target. HF and HF's SGLang goldens use bf16-dequantized experts and are a different function [S https://thinkingmachines.ai/blog/end-to-end-4-bit-training/; transformers core_model_loading.py#L831-L875].
2. Batch-shape-dependent kernel selection breaks bit equality of spec verify, prefix hits and batching in every engine (vLLM #70266/#70267, llama.cpp #31472, SGLang #54044, Strata 10/40). Exact mode needs row-invariant kernels; vLLM's invariant variant cost 1.1-2.9× step time.
3. The biggest correctness trap is visit-vs-physical-layer binding: passes 2-3 lost NVFP4 scales (PPL 130 vs 7.65, loads fine) (llama.cpp #32704), and caches, placement and byte models keyed by visit triple memory or bytes.
4. Attention-residual and loop semantics are closed: Goodfire appendix, SGLang, llama.cpp, HF and vLLM agree (pass restart from prelude, bank [B2,B3], interleaved Q/K/V/MoE message queries, 3 local streams in passes ≥2, no zero source at block start, post-sconv outputs) (GAP-MOD-06).
5. Base runs elsewhere: transformers ≥5.24.0 ships Inkling2Loop (no pass-count enforcement), llama.cpp loads Base by construction, and Base GGUF/MLX conversions exist. MLX runs Base at 31.77 tok/s on an M5 Pro with official weights. None of this has been run on this Mac.
6. Base was pretrained without BOS; <|endoftext|> 199999 is its only special token, and instruct EOS 200006 must not leak into Base. The tokenizer must honour ignore_merges=true (337 unreachable entries).
7. Metal numerics: fast math is the default, safe mode still contracts, and the spec allows FTZ and RTZ. The C-mode ladder needs explicit compile flags and tested rounding and denormal behaviour; a probe in spec/05 reports denormals preserved, which contradicts the reading of the feature tables.
8. Mac bar: the best plain decode with official weights on an M4 Max is 39.28 tok/s (MLX PR #2086). 68.8 tok/s is M3 Max with DFlash2 speculation plus Q8 dense layers. rflx-infer reports 65.8 tok/s on M4 Max with lossy IQ4_NL [unverified]. Stock llama.cpp Metal is not a fair baseline: NVFP4 experts and biased attention fall back to the CPU (PR #32808 is open).
9. The ANE cannot take MoE routing, top-k or gather. It accumulates in fixed point and overflows at 32768. Its weight-read bandwidth is ~67 GB/s on base M4. So it is at most a dense prefill or drafter engine at L2/L4, never exact.
10. Long-context hazards: int32 offset overflow (our 8600-wide qkvr wraps near 250K tokens [E], below the 512K target), dense relative-bias materialisation (17 GiB at 90K) and SWA KV at full length. Kernels must compute the bias in-tile from the 1025-entry table using 64-bit or proven-bounded indices.

## Still needs measurement on this Mac (quiet machine; other agents had the GPU at P15, ~8.9 W)

- Model correctness: byte-level NVFP4/MXFP8 decode of Base (GAP-MOD-02/03, NEW-09); tiktoken vs tokenizer.json parity (MOD-04); refmath vs SGLang dumps (MOD-01/05); W4A4 vs bf16-activation KL band (NEW-04); fouroversix_mae CPU twin (NEW-05).
- Baselines: llama.cpp mainline vs Unsloth fork vs +#32808 on Base at 1K-128K with all ops on GPU (NEW-01, PERF-01); MLX #2086 and HF CPU load on Base with logit agreement (MOD-07, COM-02, NEW-11, NEW-23); best Mac ports' plain decode (COM-03, NEW-29).
- GPU: P-BW curve and SLC knee (GPU-01/02, re-check spec/05 rows); RNE / denormal / contraction bit tests per pipeline flags (GPU-07, NEW-07); row-invariance per kernel (GPU-08, NEW-03); barrier and dispatch cost and the zero-barrier claim (GPU-05, NEW-06); watchdog with display on and off (GPU-06); IOGPU wired cap (GPU-12); 19.5 GB no-copy buffer (NEW-08); decode clock state (NEW-49); launch-bound vs bandwidth-bound decode (NEW-02).
- ANE: throughput at Inkling shapes, dispatch p50/p99, op matrix, limits, IOSurface/event handoff, accumulator semantics, compile times, weight reload, unentitled private compile (ANE-01..08, NEW-10, NEW-42..47).
- CPU/SME: SME peaks and streaming switch cost (some [M] already in spec/05, unverified here), EBF16 rounding (SME-01..03, NEW-48), co-run slowdown and thermals (CO-01..03).
- Verification: Anneal in a lima VM (VER-01, NEW-35/36); Lean + Mathlib build time and disk (VER-04).
- Interp: Base routing captures (expert union, cross-pass reuse), cos_drift, d2027 on Base (SPD-04, NEW-32/33/39).
