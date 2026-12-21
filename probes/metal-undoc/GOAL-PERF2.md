# Goal PERF2: deeper undocumented Metal performance research (M4 Max, Inkling inference)

Status: **COMPLETE (2026-12-22)** — evidence commits `d628690`, `bc7dc0b`, `77dbf75`, `0283679`,
`d40bb18`, `00dbfc7`, `fcc9edc`, `d55441b`, `7d0ac7f`, `5f3bdb2`, `f21f079`, `2b05118`, `97e2f16`,
`f2ebad3`, `fe96cad`; GPU lease free, scratch cleaned, no kernel panic/GPU reset. Both ix-lean-
requested kernels delivered: block-code (kill as-is) and 5-bit head screen (fast-packed 5f, 2.53x
head-phase pipeline, 471/471 real-position exactness); formal certificate/softcap/Gumbel integration
remains with proofs/ix-lean.

Date: 2026-12-22. Owner: ix-metal. Predecessor: `probes/metal-undoc/GOAL.md` (complete, commit 73bc133).
Requirements:
1. Extend the prior Metal investigation into deeper performance-relevant, poorly documented/untested
   features: MPP cooperative_tensor fusion/chaining, MPP int4b/quantized matmul, deeper Metal 4 host
   submission (barriers/visibility, argument table, parallel encode, pipelined commits), exact-mode
   per-op math cost, bytesNoCopy/mmap zero-copy weights, bf16 numerics, G16 codegen/disassembly.
2. Safety invariants unchanged: static/compile-only first; all GPU runtime only via
   `probes/harness/ixprobe` (one GPU lease, short runs, tiny valid descriptors); no private IOGPU/AGX/ANE
   runtime calls; no sudo/system changes; no kernel panic risk; cleanup scratch.
3. Tag every number [M]/[S]/[E]/[unverified]; compare baseline vs variant interleaved in the same process
   for timing-sensitive claims; promote only reproducible >=5% speedup or clear correctness/capability gain.
4. Deliverables: `probes/results/METAL-PERF2.md` (+ raw `METAL-PERF2-*.txt`, clean ixprobe runs),
   packet card `packets/R-METAL-PERF2.md`, docs note update, comms log, commit/push own files only.
5. Wide research: local static/compile + web/primary-source subagents + local runtime AB probes.

## Candidates
- [x] MPP cooperative_tensor epilogue fusion (bit-exact, +3–15%); chained matmul/row-column reductions compile-only (static).
- [x] MPP int4b runtime packing verified (low-nibble signed; C=16.0); no M4 throughput win expected (web).
- [x] Metal 4 decode-step: sync step 2.00× vs classic (PERF1); pipelined ring 2.89× over sync; barriers/visibility findings from web/static.
- [x] Exact-mode op tax table measured (exp 1.29×, tanh 3.28×, rsqrt 2.29×, log 1.73×, sigmoid 1.23×); selective `metal::precise::*` works.
- [x] bytesNoCopy mmap weights: no copy (saves 11.51 ms/128 MB), equal warm read 451 vs 446 GB/s, cold pass 0.71 vs 0.57 ms; prefault required.
- [x] bf16 numerics: MPP bf16→f32 accumulates fp32 (2303 exact); web cast-bug caveat.
- [x] G16/static: metal-objdump only AIR; air-nt/applegpu-nt fail locally; function constants/static extents AIR findings; web agx-disassembler recipe.
- [x] MTL4CounterHeap/commit feedback documented from sources (web/static); runtime lower priority.
- [x] Ix-lean requested kernel 1: lossless bf16 block-code GEMV vs raw bf16 GEMV — codec bit-exact, naive GPU decode 2.3–3.6× slower (fails keep gate); `METAL-PERF2-BLOCKCODE.md`.
- [x] Ix-lean requested kernel 2: 5-bit certified head screen GPU probe — 471 real positions (chat/prose/code), greedy median 5/max 3926, winner kept 471/471, gather bit-exact; NaN/Inf full-head fallback tested; softcap+temp+seeded-Gumbel 471/471 exact (T=0.7/0.5); fast-packed 5f screen 672us vs 1782us (2.65x), pipeline 718 vs 1780us (2.48x), final pipeline 747 vs 1778us (2.38x), table 317MB vs 922MB; parallel reduce 42us. `METAL-PERF2-HEADSCREEN.md`; integrated CLI + `ref/ixref/head_screen.py` E2E 471/471 greedy/final/fallback, ~28.6x vs CPU reference, formal hnorm interval. Engine drop-in `engine/kernels/head_screen.metal` validated engine-style 471/471 normal + fallback 471/471; binding recipe handed to ix-lean.
- [ ] MTL4PipelineDataSetSerializer/MTL4Archive runtime (optional; classic archive already 162x).

## Acceptance
At least 3 new measured findings with clear verdicts (gain or no-gain), updated docs + packet card,
pushed to origin/main; no kernel panic; GPU lease free; scratch cleaned.
