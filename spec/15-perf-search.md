# 15 · Self-improving performance search: prefill + decode across token ranges

Goal, in one line: **for every regime cell, close the gap between measured speed and the speed-of-light ceiling,
and explain every millisecond that is left, without breaking the exactness ladder.**

Ceilings come from probes/results/ROOFLINE-BASELINE.md (measured roofline) plus the batch/context tables below.
Numbers: [M] measured, [S] source, [E] estimate.

## 1. The regime grid (the thing being optimised)

~~~text
axis            values
prompt P        1 · 16 · 128 · 512 · 2K · 8K · 32K · 128K · 256K · (1M: needs SSD or KV compression)
context C       same as P (decode position)
output G        1 · 64 · 512 · 4K
batch B         1 · 2 · 4 · 8 · 16 · 32 · 64 · 128
mode            EXACT (L0–L2 only) · FAST (L3–L4, quality-gated)
state           warm · cold (weights not resident) · thermal-soaked (10 min sustained)
metrics         TTFT · prefill tok/s · decode tok/s · ITL p50/p99 · J/token · peak RSS · wired MB
~~~

Each cell gets: ceiling, best measured, gap %, a gap waterfall, and the limiting resource.

## 2. Ceilings per cell [E from measured 510 GB/s and 15.6 TFLOPS]

Decode vs batch (MoE union of experts grows with B: distinct = 128·(1−(120/128)^B) per visit):

| B | distinct experts / visit | bytes / step | step ms | bound | ceiling tok/s (aggregate) |
|---|---|---|---|---|---|
| 1 | 8 | 5.7 GB | 11.1 | mem | 90 |
| 2 | 15.5 | 7.6 GB | 14.8 | mem | 135 |
| 4 | 29.1 | 11.0 GB | 21.6 | mem | 185 |
| 8 | 51.6 | 16.9 GB | 33.1 | mem | 242 |
| 16 | 82.4 | 25.3 GB | 49.6 | mem | 322 |
| 32 | 111.8 | 34.7 GB | 68.1 | mem | 470 |
| 64 | 125.9 | 43.4 GB | 85.1 | mem | 752 |
| 128 | 128 | 54.6 GB | 107 | ≈ balanced | ~1,200 |

Consequence: MoE punishes batching and speculative verification. Verifying k drafted tokens costs like batch k
(B=4 step is 1.95× a B=1 step). Spec decode pays off only if accepted tokens per verify > step-cost ratio.

Decode vs context (B=1): 1K 89 · 8K 86 · 32K 76 · 128K 52 · 256K 37 · 1M 14 tok/s; 1M does not fit next to weights under the default wired limit.

Prefill (GPU only): 512 → 1,377 tok/s (TTFT 0.37 s) · 4K → 1,357 · 32K → 1,212 (26 s) · 128K → 887 (144 s) · 1M → 258 (~65 min).
Exact CPU SME2 co-prefill raises the ceiling to ~2,100 tok/s (ROOFLINE-BASELINE).

## 3. The loop

~~~text
            ┌──────────────────────────────────────────────────────────────────────────────┐
            ▼                                                                              │
  pick cell with largest (weight × gap)                                                    │
            │                                                                              │
  PROPOSE  candidates from the transform library (§4) + agent-written new transforms       │
            │                                                                              │
  PREDICT  F0 analytic roofline (µs) ─▶ F1 calibrated simulator (ms) ─ prune > 90% ────────┤
            │                                                                              │
  VERIFY   exactness gate BEFORE timing: L1 bitwise vs ix-ref golden vectors;              │
           L2 distribution test for spec decode; FAST: KL / ppl / task gate                │
            │ fail → reject, record why                                                    │
  MEASURE  F2 single-op microbench (s) ─▶ F3 end-to-end cell run (min), via ixprobe,       │
           successive halving: only the top 1/4 is promoted to the next fidelity           │
            │                                                                              │
  LEARN    archive (cell, plan, result, machine fingerprint);                              │
           if |measured − predicted| > 10% → open a "why" task: write a microbench that    │
           explains the residual, update the hardware model (C-MACHINE)  ──────────────────┘
           plateau: < 1% gain over 3 rounds → mark cell frontier, name limiting resource
~~~

What makes it self-improving: the simulator gets better every time it is wrong, so pruning gets sharper.
The transform library grows, and the archive becomes the prior for the next proposal.

## 4. Search space, layered (cheapest and safest first)

| Layer | Knobs | Ladder |
|---|---|---|
| S0 kernel | tile shapes, simdgroups per threadgroup, unroll, dequant-in-register vs staged, K-split | L1 |
| S1 fusion | which ops share a dispatch; norm+gemm, router+gather, attn epilogue+wo, sconv+clip | L1 |
| S2 schedule | dispatches per command buffer, encoder reuse, ICB (indirect command buffers), overlap of CPU routing with GPU | L1 |
| S3 memory | weight layout and repack (expert-contiguous, interleaved scales), KV page layout, residency sets, wired memory (needs approval), SLC-aware ordering | L1 |
| S4 placement | GPU vs SME2 per op (exact for fp32/f16 paths); ANE only in FAST | L1 / L4 |
| S5 chunking | prefill chunk size per P; chunked prefill interleaved with decode; split-KV threshold per C | L1 |
| S6 algorithmic | spec decode drafters: prompt lookup / n-gram (free), Instruct DSpark / DFlash2 heads, small external drafter; tree width per C and B | L2 |
| S7 lossy | Q8/Q4 dense + unembed, KV quant, far-key retrieval, fewer loop passes, expert skipping | L4, quality-gated |

Domain-specific candidates the search must try:
- Lossless bf16 block code for dense + unembed weights (L1), see spec/17.
- Drafters: n-gram, then Instruct DSpark / DFlash2 heads on Base (GAP-PS-01). 1-pass self-draft is dropped: too expensive per draft (spec/17).
- Unembed is 0.93 GB/token = 17% of decode bytes: exact top-k bound with a low-rank screen is not exact; only partial-vocab tricks with proof (GAP-PS-02).
- Expert-order scheduling so that consecutive visits reuse SLC-resident experts (loop layers 6–17 run 3×; same physical weights per pass).

## 5. The score

~~~text
cell score   = achieved / ceiling   (per metric; decode uses tok/s, prefill uses TTFT)
global score = Σ_cells w_cell · log(achieved / ceiling)        w = workload mix (default below)
default mix  = chat (P 512–4K, G 256–1K, B 1)          0.40
               long-doc (P 32K–128K, G 512, B 1)        0.25
               agent loop (P 8K–64K growing, G 64, B 1) 0.20
               batch eval (P 512, G 64, B 16–64)        0.15
report       = per cell: ceiling, best, gap %, waterfall (launch · sync · dequant · occupancy · cache miss · contention · unexplained)
done         = every cell ≥ 75% of ceiling in EXACT, or its gap waterfall has "unexplained" < 5%
~~~

## 6. Anti-scam rules

- The verifier, golden vectors, harness and ceilings are read-only to search agents (separate packet ownership).
- Fixed prompt sets per cell, seeded; report warm and cold; report thermal-soaked numbers.
- EXACT and FAST are separate leaderboards; a FAST result never fills an EXACT cell.
- Every number carries its plan hash, git sha, macOS build, Metal compiler version and ixprobe trace.
- A result above its ceiling is a bug until the ceiling is explained.

## 7. Open gaps
- GAP-PS-01 acceptance rate of prompt-lookup, DSpark and DFlash2 drafts on the base model.
- GAP-PS-02 any exact shortcut for the 0.93 GB unembed read at B=1.
- GAP-PS-03 simulator error after calibration (target ±10% ranking).
- GAP-PS-04 SLC reuse across the 3 loop passes (is any pass-2/3 weight read served from cache?).
- GAP-PS-05 sustained thermal throttle curve over 10–30 min decode.
