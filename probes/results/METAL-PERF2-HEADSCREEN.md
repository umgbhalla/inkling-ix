# METAL-PERF2-HEADSCREEN — 5-bit certified output-head screen GPU probe (M4 Max) [M]

Date: 2026-12-22. Owner: ix-metal. Sources: `probes/metal-undoc/head_screen.metal`,
`probes/metal-undoc/head_screen_probe.swift`, `probes/metal-undoc/head_screen_prep.py`.
Raw output: `probes/results/METAL-PERF2-headscreen.txt`, clean ixprobe run
`probes/results/clean/METAL-perf2-headscreen/run-1.{out,meta}` (clean=1, wall 4.97 s,
no kernel panic). All GPU runtime via `probes/harness/ixprobe --lease gpu`.

## Data and layout
- Real weights: official `model.llm.unembed.weight` BF16, first 200,058 real rows × 2304 [S].
- Real activations: ix-lean dump `chat.npz` key `y`, float32 [151,2304], bf16-exact values,
  median ‖y‖₂ = 182.7 [M] (proxy norm 1 was not real; ix-lean 5-bit real 471-position stats:
  median 5 / p90 143 / max 3778; this dump: median 14 / p90 113 / max 2708).
- Quantizer: block 32 along K, `m=max|x|`, stored fp16 scale `s=fp16(m/15)`, codes `rint(x/s)`
  clipped ±15, stored `q=code*s`; row error `e_i=‖w_i−q_i‖₂` rounded up to float32.
  Packed form: 20 B codes/block + 2 B scale = 1584 B/row = **316.9 MB** total (saves 605 MB vs
  raw head 922 MB). Unpacked-byte form (`codes8.bin`): 2448 B/row = 489.8 MB.

## Kernels and evolution (all correctness gates in probe)
1. `head_screen` packed 5-bit, 1 weight/thread/lane (naive): 164 GB/s effective, 0.93–0.95×
   vs raw baseline → reject.
2. `head_screen8` unpacked byte/weight, 32 threads/row: ~1122 µs (437 GB/s), 1.61× screen-only.
3. **`head_screen5f` fast packed 5-bit** (kept): 4 lanes per 32-weight block, each lane decodes
   8 consecutive 5-bit codes from 5 bytes (one 40-bit chunk), 32 lanes cover 8 blocks per step
   (`nb=72` divisible by 8); 658.9 µs/token = **481 GB/s** (94% of baseline's 511 GB/s roof),
   screen-only **2.74×** faster than raw baseline while reading only 317 MB.
4. Reduce/compact: original single-threadgroup 1024-thread scan ~102–110 µs; replaced by parallel
   two-stage `head_max_partial` (128×256, atomic-free partial max + reset count) →
   `head_compact` (128×256, per-threadgroup max of 128 partials, atomic survivor append) with
   `memoryBarrier(scope:.buffers)`: **39.9 µs batched** (~2.6× faster reduce).
5. `head_gather` exact full-row bf16 dot for survivors ~16–21 µs; indirect dispatch via
   `MTLDispatchThreadgroupsIndirectArguments` in `count` buffer (reducer writes count as
   threadgroups.x) avoids host readback. `head_baseline`/`head_gather` share identical fixed
   64-thread/row f32 accumulation order.

## Correctness on 151 real positions [M]
- All three screen variants give identical candidate counts:
  **median 14, p90 113, max 2708, mean 61.7 rows; 0 over cap 16384**.
- **kept_winner = 151/151**, **gather_bit_exact = 151/151**, **top1_agree = 151/151** for
  packed-naive, unpacked-byte, fast-packed 5f, and single-command-buffer indirect pipeline.
  Candidate full-row gather logits match baseline logits bit-for-bit.
- Certificate caveat: probe, not proof. `rowerr` was rounded up, but `hnorm` is double→float
  rounded (not proven upward), screen accumulation is f32 with rounding, softcap/Gumbel/temperature
  not exercised (greedy logits only); production needs outward-rounded interval bounds, screen+
  production error terms, NaN/Inf/tie fallback, and Lean integration per `PERF2-IXLEAN-KERNELS.md`.

## Timing (M=1 head phase) [M]
- Interleaved ABAB same process (median of 5 rounds):
  baseline **1804 µs** (511 GB/s, 922 MB); `head_screen5f` **659 µs** (481 GB/s, 317 MB) →
  **2.74×** screen-only; `head_screen8` 1122 µs (1.61×).
- **Batched full pipeline vs baseline** (each token = screen→reduce→indirect gather in one
  command buffer; 10 tokens/batch, ABAB 5 rounds):
  **fast-packed hypothetic pipeline 704 µs/token vs baseline 1788 µs/token = 2.54× speedup**
  (meets ≥1.15× gate with margin; count0=1 expected); unpacked-byte pipeline 1165 vs 1799 µs
  = 1.54×.
- Byte effect: packet table 316.9 MB vs raw head 922 MB (−605 MB/token, 2.91× fewer head bytes).
  Screen kernel is at 94% of measured bandwidth roof; reduce 40 µs is the remaining overhead.
- Separated per-position sync loops show lower ratios (host sync/GPU clock gaps dominate);
  production must batch/pipeline screen→reduce→gather and avoid host readback (indirect works).
- Verdict: **fast-packed 5-bit head screen is a clear win on real activations** (median 14 rows,
  winner kept 151/151, gather bit-exact, 2.54× head-phase speedup, 605 MB/token saved), pending
  formal certificate hardening and validation on more/mixed texts.
