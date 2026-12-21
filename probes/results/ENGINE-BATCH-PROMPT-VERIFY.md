# ENGINE-BATCH-PROMPT-VERIFY — merged batched prompt reprofile + rejected variants [M]

Date: 2026-12-22. Owner: ix-metal. Base `40d3d99` (`origin/main`, ix-lean batched prompt chunk 32).

## Merged batched-prompt verification [M]
- Clean run `METAL-perf2-engine-batch-verify`:
  - Full 26-token trace **byte-identical** to pre-batch `d896ebd` baseline (`TRACE_IDENTICAL=0`).
  - 128/128 greedy IDs match; `engine/check.py` final y error 0.8091; `engine/loss.py` engine
    1.1169 vs ref 1.1144 nats, top token 1.000, GPU pick=argmax 1.000.
  - Prompt 26 tokens: **0.28 s** (was ~0.61 s before chunked prompt; ix-lean measured 1208 tokens
    25 s -> 6 s); decode 65.6 tok/s / 15.24 ms GPU/token.
- Profile of `40d3d99` (`METAL-perf2-engine-40d3-profile`, clean=1): 65.5 tok/s decode,
  15.19 ms GPU; prompt 26 tokens in 0.28 s. Top stages: expert_nvfp4 3.931, dense q/k/v/gate
  3.215, wo_conv 1.599, attention_all 1.124, attn_res 0.695, attn_res_norm 0.675,
  head_screen5f 0.658, expert_mxfp8 0.571, gate gemv+quant 0.492, rms_norm 0.393 ms.

## Remaining non-ceiling candidates tested, all rejected (no reproducible gain) [M]
- `head_screen5f` outer unroll 9: isolated kernel ABBA hash-equal, old 1088.4/new 1082.6 us
  (**1.005x**, neutral; `METAL-perf2-head-kernel-ab`).
- `head_screen5f` 4 rows/threadgroup (128 threads, 4 warps): hash-equal, old 959.8/new 969.7 us
  (**0.990x**, slower; `METAL-perf2-head4-kernel-ab`).
- `head_screen5f` aligned-u32 load / branchless full-group variants: earlier trace-identical
  attempts gave at most ~1.015x in isolated kernel and neutral engine A/B; not adopted.
- `expert_mxfp8` unroll_count(12): clean paired engine A/B (`METAL-perf2-engine-mx-unroll12-ab`,
  BASE/NEW/NEW/BASE): base 65.1/65.0 tok/s (15.35/15.38 ms GPU) vs new 65.2/64.9 (15.32/15.39 ms)
  — neutral; kept unroll 6.
- `attention_all` bitmask replacing `% RING`: **invalid** — RING is 1056 (window + 32 chunk
  rows), not a power of two, so `(RING-1)=1055` corrupts local row mapping. Isolated kernel hash
  check caught it (`HASH_EQUAL false`, old 43.21/new 45.17 us; `METAL-perf2-attn-mask-kernel-ab`).
  Reverted; modulo stays correct. (Important: never replace `% RING` with a bitmask unless RING
  becomes a power of two and KVLayout.ring changes together.)
- Diagnostics: ix-lean confirmed direct `engine/build/ix` runs outside ixprobe during 04:09–04:16
  spoiled earlier timings; those samples discarded. All evidence above is from clean runs with
  the shared lease and quiet GPU.
