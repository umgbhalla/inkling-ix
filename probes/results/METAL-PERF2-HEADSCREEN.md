# METAL-PERF2-HEADSCREEN — 5-bit certified output-head screen GPU probe (M4 Max) [M]

Date: 2026-12-22. Owner: ix-metal. Sources: `probes/metal-undoc/head_screen.metal`,
`probes/metal-undoc/head_screen_probe.swift`, `probes/metal-undoc/head_screen_prep.py`.
Raw output: `probes/results/METAL-PERF2-headscreen.txt`, clean ixprobe run
`probes/results/clean/METAL-perf2-headscreen/run-1.{out,meta}` (clean=1, wall 3.7 s, max_other_cpu=109%,
load 2.9; no kernel panic). All GPU runtime via `probes/harness/ixprobe --lease gpu`.

## Data and layout
- Real weights: official `model.llm.unembed.weight` BF16, first 200,058 real rows × 2304 [S].
- Real activations: ix-lean dump `chat.npz` key `y`, float32 [151,2304], bf16-exact values,
  median ‖y‖₂ = 182.7 [M] (matches ix-lean's warning: proxy norm 1 was not real; 5-bit screen on
  this dump leaves median 14 rows vs their 5-bit real 471-position median 5 / p90 143 / max 3778).
- Quantizer: block 32 along K, `m=max|x|`, stored fp16 scale `s=fp16(m/15)`, codes `rint(x/s)`
  clipped ±15, stored `q=code*s`; row error `e_i=‖w_i−q_i‖₂` rounded up to float32. Packed form:
  20 B codes/block + 2 B scale = 1584 B/row = 316.9 MB total (tableMB in output).
  Unpacked-byte form (`codes8.bin`, each 5-bit code stored as `code+16` in one byte): 2448 B/row
  = 489.8 MB table, minimal decode instructions.

## Kernels (all bitwise/reference gates in probe)
1. `head_screen` (packed 5-bit, 32 threads/row): decodes 5-bit fields with overlapping unaligned
   16-bit loads per block; 164 GB/s effective (ALU/instruction bound) — **slower than raw baseline**
   (0.94–0.95×) → reject.
2. `head_screen8` (unpacked byte per weight, 32 threads/row): one byte load + fp16 scale + f32 fma;
   data measure **~1126–1143 µs/token** at **429–436 GB/s** while full raw BF16 head
   `head_baseline` is ~1815–1847 µs/token (499–516 GB/s), kernel-only ratio **1.61–1.62×**.
3. `head_reduce` (1 threadgroup 1024 threads, `lo=max(low)`, compact `high>=lo` inclusive; atomic
   ids): ~102–107 µs batched; `head_gather` exact full-row bf16 dot for survivors: ~16–22 µs.
4. `head_gather` indirect dispatch via `MTLDispatchThreadgroupsIndirectArguments` in `count` buffer
   (1030) avoids host readback for candidate count; pipeline correctness gates all passed.
   `head_baseline` and `head_gather` use identical 64-thread/row fixed f32 accumulation order.

## Correctness on 151 real positions [M]
- Packed and unpacked screens give identical candidate counts:
  **median 14, p90 113, max 2708, mean 61.7 rows; 0 over cap 16384** on this text
  (ix-lean 471-position real stats: median 5, p90 143, max 3778).
- **kept_winner = 151/151**, **gather_bit_exact = 151/151**, **top1_agree = 151/151** (both
  variants and single-cmd indirect pipeline). Candidate full-row gather logits match baseline
  logits bit-for-bit.
- Floating-point certificate caveat: this is a probe, not a proof. `rowerr` was rounded up, but
  `hnorm` is double→float rounded (not proven upward), screen accumulation is f32 and the screen
  itself has rounding error; production needs outward-rounded bounds/interval ops, screen+production
  error terms, NaN/Inf/tie fallback, and proof/Lean integration per `PERF2-IXLEAN-KERNELS.md`.
  Softcap/Gumbel/temperature monotone bounds are not exercised here (greedy logits only).

## Timing (M=1 head phase) [M]
- Kernel-only interleaved ABAB (same process): raw baseline ~1815–1847 µs; unpacked screen8
  ~1126–1143 µs → **1.61–1.62×** faster than full raw head for the screen step alone.
- **Batched full pipeline vs baseline**: 3-encoder command buffer per token
  (`head_screen8` → `head_reduce` → indirect `head_gather`), 10 tokens/batch, ABAB 5 rounds:
  **pipeline 1271 µs/token vs baseline 1828 µs/token = 1.44× speedup** (count0=1 matched
  expected). This meets the pre-registered ≥1.15× speed gate on this dump.
- Separated per-position loop (host wait + logits scan between every kernel) shows only
  ~1.01–1.22× because host sync/GPU clock gaps dominate; production must batch/pipeline
  screen→reduce→gather and avoid host readback (indirect dispatch works).
- Byte effect: unpacked table 490 MB vs raw head 922 MB (−432 MB/token, ~1.9× head bytes);
  packed table 317 MB saves 605 MB but its decode is too slow on M4 Max. Reduction (~0.10 ms)
  is now the main non-screen overhead; further wins available by optimizing reduce/fusion.
- Verdict: **unpacked-byte 5-bit certified screen is promising and meets the GPU speed gate on
  real activations for 151 positions** (median 14 candidates, 1.44× pipeline speedup, 1.9× fewer
  head bytes), subject to formal certificate hardening and wider-text validation. Packed 5-bit
  decode is killed for now.
