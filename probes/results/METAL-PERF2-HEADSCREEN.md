# METAL-PERF2-HEADSCREEN — 5-bit certified output-head screen GPU probe (M4 Max) [M]

Date: 2026-12-22. Owner: ix-metal. Sources: `probes/metal-undoc/head_screen.metal`,
`probes/metal-undoc/head_screen_probe.swift`, `probes/metal-undoc/head_screen_prep.py`.
Raw output: `probes/results/METAL-PERF2-headscreen.txt`, clean ixprobe run
`probes/results/clean/METAL-perf2-headscreen/run-1.{out,meta}` (clean=1, wall 16.25 s,
no kernel panic). All GPU runtime via `probes/harness/ixprobe --lease gpu`.

## Data and layout
- Real weights: official `model.llm.unembed.weight` BF16, first 200,058 real rows × 2304 [S].
- Real activations: ix-lean dumps `chat.npz` (151), `prose.npz` (160), `code.npz` (160) combined
  = **471 positions**, key `y`, float32 [471,2304], bf16-exact values, median ‖y‖₂ = 177.0 [M]
  (proxy norm 1 was not real). ix-lean 5-bit real 471-position stats: median 5 / p90 143 / max
  3778; this conservative-margin/fp16-scale build: median 5 / p90 149 / max 3926 (slightly wider
  margin/scale increases a few candidates).
- Quantizer: block 32 along K, `m=max|x|`, stored fp16 scale `s=fp16(m/15)`, codes `rint(x/s)`
  clipped ±15, stored `q=code*s`; conservative row error
  `e_i=up(‖w_i−q_i‖₂ + γ_D(‖w_i‖₂+‖q_i‖₂))` with `γ_D=D·u/(1−D·u)`, `u=2^-24` (covers screen
  and production f32 dot rounding), rounded up to float32. Kernel rounds `E=rowerr*||h||` up and
  `s±E` outward (`nextafter`); Swift `hnorm` uses outward `nextUp`.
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

## Correctness on 471 real positions [M] (conservative-margin build)
- All three screen variants give identical candidate counts:
  **median 5, p90 149, max 3926, mean 85.0 rows; 0 over cap 16384**.
- **kept_winner = 471/471**, **gather_bit_exact = 471/471**, **top1_agree = 471/471** for
  packed-naive, unpacked-byte, fast-packed 5f, and single-command-buffer indirect pipeline.
  Candidate full-row gather logits match baseline logits bit-for-bit.
- Certificate relation to `SumError.lean` `certified_head`: radius requirement
  `||h||·e_i + εs + εf` with Higham `2((1+u)^d−1)` (d≈104 for actual 72-term lane + 32-reduce
  chain → ≈1.25e-5) is dominated by our `γ_D=D·u/(1−D·u)=1.37e-4` margin, applied to
  `(||w_i||+||q_i||) ≥ ||w_i||+e_i`; kernel E/low/high and hnorm are outward-rounded. Remaining
  caveats: hnorm double accumulation is not formally proven as an interval, softcap/Gumbel/
  temperature are not exercised (greedy logits only), NaN/Inf/tie fallback and Lean integration
  remain per `PERF2-IXLEAN-KERNELS.md`; ix-lean asks NaN/Inf → full-head fallback.

## Formal outward `||h||₂` interval [M / proof sketch]
- `head_screen_probe.swift` and `head_screen_cli.swift` now compute:
  `S = Σ (double)h_k²` (each bf16/f32 value is exact in f64; its square has ≤48
  significand bits, exact in f64); sequential f64 sum of `n=2304` nonnegative terms has relative
  error `≤ (n−1)u/(1−(n−1)u) < 2.6e-13 < 2^-40` (`u=2^-53`); use
  `hnorm = Float(sqrt(S * (1 + 2^-40))).nextUp`. The `2^-40` nudge covers sum + f64 sqrt
  rounding and `nextUp` covers double→f32 rounding, so `hnorm ≥ ||h||₂` outward; non-finite `h`
  rows are detected and routed to full head. This supplies the `|h|` upward-rounding obligation
  of `SumError.certified_head` (row error already carries the conservative `γ_D` margin with
  outward rounding).

## Production integration + end-to-end validation on 471 positions [M]
- New reusable runtime `probes/metal-undoc/head_screen_cli.swift` (fast-packed 5f screen →
  parallel reduce → indirect gather, greedy or final softcap/temperature/Gumbel, absent/failing
  bounds or non-finite `h` → full-head baseline kernel) and integration module
  `ref/ixref/head_screen.py` (`build_table`, `run_gpu_head`, `reference_head_tokens_multi`,
  same Gumbel hash/softcap as MSL). End-to-end test driver:
  `probes/metal-undoc/head_screen_e2e.py`.
- Clean ixprobe run `METAL-perf2-headscreen-e2e` (clean=1, wall 3.50 s): compare GPU CLI tokens
  against the CPU full-head reference (`30*tanh(y @ W.T / 30)` over official weights) on
  `chat+prose+code = 471` positions. CLI now **batches up to 16 tokens per command buffer**
  (`batch=16`), amortizing host commit/wait and fallback checks:
  - **Greedy: match 471/471**, median 5 candidates, max 3926, fallback 0;
    `parallel_gpu_us=774.2`, `parallel_wall_us=814.6`, `total_ms=386.2` (was 466.3 µs-total
    unbatched → **1.21× runtime gain**; ~0.82 ms/token incl. fallback check).
  - **Final softcap + T=0.7 + seed=12345: match 471/471**, median 10, max 2962, fallback 0;
    `parallel_gpu_us=808.7`, `total_ms=401.0` (was 470.7 → **1.17×**).
  - **Corrupted-table fallback** (`rowerr[0]=NaN`, symlinked codes/scales): forced
    **fallback=471/471** and **match=471/471** against reference greedy tokens; batched fallback
    path total 1538 ms vs 1804 ms unbatched.
  - **CPU reference timing**: both profiles 471 positions took **30.75 s** this run (26.79 s
    earlier; CPU-load dependent); GPU runtime internal totals 386+401 = 787 ms for both profiles
    → **~39× head-phase speedup vs CPU reference** (conservative prior-run 28.6×; wall including
    CLI startup 1.11+0.58 s = ~18×). Compared to raw GPU bf16 head baseline the speedups are
    2.48× greedy / 2.38× final-score (`METAL-PERF2`).
- Artifacts: `probes/results/METAL-PERF2-headscreen-e2e.txt`,
  `probes/results/clean/METAL-perf2-headscreen-e2e/run-1.*`; full-table builder produces the
  same 316.9 MB fast-packed table from official weights.

## Engine drop-in path (`engine/kernels/head_screen.metal`) [M]
- Added self-contained engine kernels (include `engine/kernels/common.h`, compile cleanly with
  `-O2 -fno-fast-math`): `head_hnorm` (GPU-only outward float32 norm with 2e-4 margin + next ulp;
  `n*u=1.37e-4<2e-4`), `head_screen5f`, `head_reduce_max`, `head_compact` (per-threadgroup lo, no
  global lo race), `head_gather` (32-lane ushort2/float2 order bit-identical to engine `gemv`),
  `head_full_fallback` (indirect grid 0 normally, rows on fallback), `head_pick` (candidate argmax
  or full-fallback argmax, lower-id tie).
- Standalone engine-style harness `probes/metal-undoc/head_screen_engine_probe.swift` mimics
  `Engine.swift`: one `makeComputeCommandEncoder(dispatchType: .concurrent)` per token with explicit
  `memoryBarrier(scope: .buffers)` between stages, 7 dispatches (incl. indirect gather/fallback),
  hnorm computed entirely on GPU. Validated on 471 real positions (`chat+prose+code`) against CPU
  full-head reference: **normal match 471/471** (median 5, max 3929, fallback 0, GPU 1082-1170 µs,
  wall 1272-1358 µs/token) and **corrupted-table `rowerr[0]=NaN` match 471/471 with fallback 471/471**
  (GPU 2716 µs). Clean ixprobe run `METAL-perf2-headscreen-engine` (clean=1, wall 2.93 s).
- `Engine.swift` binding recipe written in `probes/metal-undoc/head_screen_engine_binding.md`
  (table buffers, ctrl/fargs layout, 7 dispatch calls). **Wired into `engine/Engine.swift` in
  branch `pk/E-HEADSCREEN`** with `engine/build_head.py` table builder: clean ixprobe decode
  128 tokens gives **33.5–33.6 tok/s (29.77–29.78 ms GPU)** vs raw baseline **32.3 tok/s
  (30.88 ms GPU)** = **+3.8–4.0%**, with **128/128 greedy IDs identical** to `72e32f1`, and
  `engine/check.py`/`loss.py` clean (loss 1.1181 vs ref 1.1144). See `ENGINE-HEADSCREEN.md`.

## NaN/Inf-to-full-head fallback + softcap/temperature/Gumbel validation [M]
- Reducer (`head_max_partial` resets `count=0, fallback=0`; `head_compact` sets `fallback=1` on
  any non-finite low/high or candidate overflow `pos >= cap`) now supports full-head fallback.
  `FALLBACK_TEST nan=1 inf=1 clean=0` confirms injected NaN and +Inf row errors trigger fallback
  and clean data does not. (During development the seeded Gumbel `u` could round to 1.0 in f32,
  producing +Inf noise and triggering fallback on 6/471 positions; caught by fallback, fixed by
  clamping `u` to `[1e-7, 0.9999999]`.)
- **Softcap + temperature + seeded Gumbel path** (`head_screen5f_final` applies monotone
  `30*tanh(x/30)`, divides by T, adds deterministic per-row Gumbel noise before bounds; parallel
  `head_baseline_final` and `head_gather_final` use the identical formula/seed):
  - T=0.7, seed=12345, 471 positions: median 10, p90 153, max 2962, fallback 0, over_cap 0,
    **kept_winner 471/471, gather_bit_exact 471/471, top1_agree 471/471**.
  - T=0.5, seed=777, 471 positions: median 6, p90 155, max 4860, fallback 0, over_cap 0,
    **kept_winner 471/471, gather_bit_exact 471/471, top1_agree 471/471**.
  - Final-score batched pipeline T=0.7: **747 µs vs 1778 µs full final baseline = 2.38×**.

## Timing (M=1 head phase) [M]
- Interleaved ABAB same process (median of 5 rounds):
  baseline **1782 µs** (517 GB/s, 922 MB); `head_screen5f` **672 µs** (471 GB/s, 317 MB) →
  **2.65×** screen-only; `head_screen8` 1132 µs (1.57×).
- **Batched full pipeline vs baseline** (each token = screen→reduce→indirect gather in one
  command buffer; 10 tokens/batch, ABAB 5 rounds):
  **fast-packed pipeline 718 µs/token vs baseline 1780 µs/token = 2.48× speedup**
  (meets ≥1.15× gate with margin; count0=1 expected); unpacked-byte pipeline 1178 vs 1789 µs
  = 1.52×.
- Byte effect: packet table 316.9 MB vs raw head 922 MB (−605 MB/token, 2.91× fewer head bytes).
  Screen kernel is at 94% of measured bandwidth roof; reduce 40 µs is the remaining overhead.
- Separated per-position sync loops show lower ratios (host sync/GPU clock gaps dominate);
  production must batch/pipeline screen→reduce→gather and avoid host readback (indirect works).
- Verdict: **fast-packed 5-bit head screen is a clear win on real activations** (471 positions,
  median 5 rows, winner kept 471/471, gather bit-exact, 2.48× greedy / 2.38× final-score pipeline
  speedup, 605 MB/token saved, NaN/Inf fallback tested, softcap/temperature/seeded-Gumbel path
  471/471 exact). Remaining: formal hnorm interval proof + production integration.
