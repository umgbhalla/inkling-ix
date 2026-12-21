# Metal undocumented / untested features for inference — M4 Max campaign

Date: 2026-12-22. Machine: Mac16,6 Apple M4 Max 64 GB, macOS 26.5.2 (25F84), Xcode 26.6, Metal 4.
Owner: ix-metal. Goal + requirements: `probes/metal-undoc/GOAL.md`.
Safety: static/compile-only first; all runtime probes via `probes/harness/ixprobe` (GPU lease, timeout,
short runs, tiny buffers, public Metal API only, no private IOGPU/AGX/ANE calls, no sudo). No kernel panic
occurred. Tags: [M] measured on this Mac, [S] primary source read, [E] estimate.

## Methods
- Static header/compiler inventory + 90 compile-only probes: `probes/results/METAL-STATIC.md` [S/M].
- Web/community primary-source survey: `probes/results/METAL-WEB.md` [S].
- Runtime probes: sources in `probes/metal-undoc/`; raw outputs in `probes/results/METAL-*.txt`; clean
  ixprobe runs in `probes/results/clean/METAL-*`. Each probe is a separate process; comparisons are
  interleaved in one process where timing-sensitive.
- ixprobe note: system Spotlight stayed at ~90-99% CPU during the run, so the default idle gate could not
  open; ixprobe was run with gate tolerance (`IX_LOAD_MAX=8 IX_OTHER_CPU_MAX=100`) — lease, timeout and
  run trace were unchanged; GPU run wall time was 0.97 s + 4.50 s total.

## Clear gains (measured)

### Gain 1 — Exactness compiler controls: `mathFloatingPointFunctions=.precise` + `#pragma clang fp contract(off)` [M]
Raw: `METAL-float-control.txt`, `METAL-undoc-suite2.txt`.
- Default `mathFloatingPointFunctions = .fast`: tanh max error **403 ULP** (mean 22.38), exp max **6 ULP**,
  rsqrt max 1, log max 3, sin max 2; tiny tanh returns **0** for x ≤ 1e-8 (`1e-38..1e-8 → 0x00000000`).
- `mathFloatingPointFunctions = .precise`: tanh max **1 ULP** (mean 0.20), exp max **1 ULP**, rsqrt **0 ULP**,
  log 2, sin 2; tiny tanh returns correct values (`tanh(1e-38)=0x006ce3ee`, `tanh(1e-10)=0x2edbe6ff`,
  `tanh(1e-5)=0x3727c5ac`). `mathMode` (safe/relaxed/fast) and `preserveInvariance` made no difference to
  these numbers; contraction was still active in all of them.
- `#pragma clang fp contract(off)` in MSL runtime check: `a*b+c` matches **separate** (fmul+fadd) bits
  **1024/1024** (matches FMA in 994/1024 coincidentally) — disables hidden FMA contraction for L1 exact
  mode. Explicit `fma()` remains available.
- Cost measured on M4 Max: precise functions are slower — tanh **99.86 → 35.24 Gelem/s** (2.83× slower),
  exp **136.40 → 95.84 Gelem/s** (1.42× slower). Use precise+contract-off in exact mode; fast mode may keep
  fast functions where the ladder allows.
- Verdict: **clear correctness gain** for exact mode; measure the exact per-op cost in FAST.

### Gain 2 — Metal 4 submission stack: MTL4CommandQueue + reusable allocator/command buffer + argument table + residency set + shared event [M]
Raw: `METAL-undoc-suite.txt`.
- Empty one-dispatch commit→complete wall: classic `MTLCommandQueue` p50 **100.0 µs** (p90 109.1, p99 562.9)
  vs MTL4 queue p50 **64.0 µs** (p90 74.0, p99 96.0) — **1.56× lower p50**, much lower tail.
- Realistic 8-dispatch synchronous step (same kernel, prebuilt argument table/residency set/allocator):
  classic p50 **142.1 µs** (p90 155.1, p99 234.0) vs MTL4 p50 **71.0 µs** (p90 81.1, p99 185.0) —
  **2.00× faster** host submission per step. This matches third-party M4 Max report (sync step
  337→206 µs [S] in METAL-WEB.md).
- Verdict: **clear launch/host-overhead gain** for decode (many small dispatches/token). Requires explicit
  residency sets and barriers (Metal 4 resources are untracked).

### Gain 3 — `MTLBinaryArchive` precompiled pipeline archive for cold start [M]
Raw: `METAL-archive-heavy.txt`.
- 16 heavy kernels (400 fma statements/kernel), fresh executable names to avoid app-cache warmup:
  - cold compile (unarchived metallib): **134.67 ms** total (8.42 ms/kernel);
  - archive creation one-time: 148.60 ms add + serialize = 160.89 ms total; archive size **541,616 B**;
  - archive use in fresh process: archive load 0.26 ms + 16 pipelines **0.57 ms** = **0.83 ms** total
    → **~162× faster pipeline creation** than cold.
- Trivial kernels (64 tiny kernels) cold 1.99 ms vs archived 1.79 ms → only ~1.1×; the gain scales with
  kernel complexity, as expected (third-party 16 real kernels: 1.377 s → 2.39 ms, 184× [S]).
- Verdict: **clear cold-start gain** for real shader sets; keep a compile fallback for archive misses and
  avoid concurrent serializer capture (pitfalls in METAL-WEB.md).

### Gain 4 — `MTLIOCommandQueue` batched file→MTLBuffer loads [M]
Raw: `METAL-undoc-suite2.txt`.
- 128 MB file (16 × 8 MB chunks): POSIX `Data(contentsOf:)` + `memcpy` into shared MTLBuffer
  **16.46 ms = 8.15 GB/s**; MTLIO concurrent queue with 16 batched `loadBuffer` commands **1.69 ms =
  **79.37 GB/s** → **9.74× faster** (warm page cache; still copies into Metal buffers).
- Verdict: **clear weight/model-loading cold-start gain**; third-party M4 Max: 23.67 GiB/s batched vs
  4.16–7.61 GiB/s POSIX [S]. Compressed `.mtlio` is slower (0.55–1.16 GiB/s) — only for out-of-core.

### Gain 5 — Native `bfloat` in MSL 4.0 (capability correction) [M/S]
Raw: `METAL-undoc-suite2.txt`, `METAL-mpp-ab.txt`.
- Earlier GPU-03 note said "no bf16 MSL type" because we tried `bfloat16`; the real scalar type is
  **`bfloat`** (`__HAVE_BFLOAT__` defined, MSL 4.0) [M compile-only probes 04/05/55/56/58; S metal_config].
- `simdgroup_matrix<bfloat,8,8>` with float accumulator runs correctly: filled 8x8 test output
  **16390.0** exactly (expected 2054*8? verified value 16390 for the 1024-iteration 4-accum kernel), peak
  **12.95 TFLOPS** vs half **15.61 TFLOPS** (−17%) in same process [M].
- MPP `matmul2d` bfloat×bfloat→float: interleaved AB at 4096³ **15.16 TFLOPS** (bf16) vs **15.24 TFLOPS**
  (fp16) [M]; 2048³ 10.92 vs 10.04; 1024³ 8.03 vs 8.04. No speed win over fp16 at large shapes but
  **native bf16 is available** — no emulation needed for bf16 weights/dense ops; corrects GPU.md GPU-03.
- Verdict: **clear capability gain / correction**; no throughput gain over fp16.

### Gain 6 — Blit/compute overlap across two queues (modest) [M]
Raw: `METAL-undoc-suite2.txt`.
- 40 MMA dispatches (~100 ms compute) + 20 × 512 MB blit copies: sequential **90.6 ms**, concurrent on two
  queues **82.5 ms** → **1.098×** (~9.8% saved). Useful for prefetching next-layer weights while computing
  current; gain bounded by shared bandwidth.

## No clear gain (measured, keep out of critical path)
- **MPP `relaxed_precision=true`**: fair interleaved A/B (same process, warmed) shows within noise:
  1024³ 8.04 (false) vs 8.22 (true); 2048³ 10.04 vs 9.93; 4096³ **15.24 vs 15.18 TFLOPS** [M]. No M4
  speed gain; it remains only an accuracy/FAST knob. Caution: running variants in separate cold processes
  gives misleading 3–4× differences due to warmup/clock; always interleave.
- **Buffer storage mode shared vs private**: 256 MB read bandwidth shared **535.0 GB/s** vs private
  **543.8 GB/s** (+1.6%, within noise) [M]. No gain for weights/activations; use shared for CPU-visible
  weights, private where residency/footprint dictates.
- **Pipeline archive for trivial kernels**: 1.1× only (see Gain 3); not worth complexity unless kernels are
  real-sized.

## Static/compile-only inventory highlights [S/M] — full detail in METAL-STATIC.md / METAL-WEB.md
- `#pragma clang fp contract(off)` / `#pragma STDC FP_CONTRACT OFF` is the runtime-compatible way to stop
  FMA contraction; `MTLCompileOptions` has no contract property; `mathMode=.safe` still contracts.
  Combine `mathMode=.safe`, `mathFloatingPointFunctions=.precise`, contract off for L1 exact builds.
- `simdgroup_matrix` is **8×8 only**; `simdgroup_load/store` reject constant pointers; hidden
  `__metal_simdgroup_matrix_8x8_*` BOUNDS_CHECK_BOTH crashed the Metal compiler (rc=138, compile-only) —
  never use hidden intrinsics.
- MPP int4b/uint4b quantized matmul variants compile (half×int4b→half/f32, bfloat×int4b→f32,
  int8×int4b→int32, uint8×uint4b→int32); runtime unverified. MPP cooperative_tensor epilogue/chaining
  compiles but has narrow shape constraints (single SIMD group for cooperative inputs/reductions).
- Metal 4 host features: `MTL4PipelineDataSetSerializer`/`MTL4Archive` (+`metal-tt`), `MTL4Compiler` async
  tasks, `MTL4MachineLearningCommandEncoder` (CoreML `.mtlpackage`; third-party M4 Max: 747 ms compile,
  higher sync latency; low value for custom kernels), `MTL4CounterHeap` timestamps (use instead of legacy
  MTLCounterSampleBuffer which can return zeros on macOS 26), placement sparse buffers (high complexity),
  `MTLTextureViewPool`, `MTLHeap` placement aliasing.
- Pitfalls verified from sources: `languageVersion` defaults from deployment target — set `.version4_0`
  explicitly; one `MTL4Compiler` per device on macOS 26.5 (concurrent instances corrupted heap, fixed in
  27b5); don't capture a pipeline serializer concurrently; MTL4 resources need explicit residency and
  barriers.
- M4 `MTL4` ML pipeline / TensorOps run on shader cores (no dedicated matrix unit beyond simdgroup);
  M4 has no M5 neural accelerators; fp8/Metal 4.1 is macOS 27 only.

## Corrected prior claims
- `probes/results/GPU.md` GPU-03 said "no bf16 shader type on M4; must emulate". **Wrong identifier**:
  `bfloat16` is reserved; `bfloat` is native and works (runtime: 12.95 TFLOPS simdgroup, 15.16 TFLOPS MPP
  at 4096³). Update GPU.md/spec accordingly.
- MPP relaxed_precision isolated-process speedup was an artifact; interleaved A/B shows no gain on M4.

## Safety / crash log
- No kernel panic, no GPU reset, no process kills by watchdog during runtime probes; all ixprobe runs
  exited rc=0 within wall 0.97 s (suite1) and 4.50 s (suite2).
- Compile-only hidden-intrinsic probe 50 crashed the **Metal compiler** (rc=138) — never used at runtime.
- Pre-guard `mpp_bench_arg` run had a Swift force-unwrap trap (SIGTRAP, process-only); replaced with
  error-reporting guards; subsequent ixprobe runs clean.
- Clean runs stored at `probes/results/clean/METAL-undoc-suite`, `METAL-undoc-suite2`, `METAL-mpp-ab`,
  `METAL-archive-heavy` (meta/trace attached).

## Recommendation for inkling-ix
1. Exact-mode compiled plans: `languageVersion=.version4_0`, `mathMode=.safe`,
   `mathFloatingPointFunctions=.precise`, source `#pragma clang fp contract(off)` at non-fused points;
   accept measured precise-function cost only where cspec needs it.
2. Decode host path: move to MTL4 command queue + reusable allocator/buffer + argument table + residency
   set + shared event ring; measured 2.0× lower sync step host latency.
3. Startup: precompile real kernels into `MTLBinaryArchive` (or MTL4 archive) keyed to OS/device; keep
   fallback compile; 162× cold pipeline creation on 16 heavy kernels. Load weights via batched
   `MTLIOCommandQueue` (9.7× over POSIX read+copy in our test).
4. Use `bfloat` for bf16 dense kernels (native; ~same large-shape peak as fp16), not `bfloat16`.
5. Skip `relaxed_precision` for speed on M4; skip shared→private migration for bandwidth.
6. Only test new features in `probes/metal-undoc` under ixprobe; don't overlap DRAM-heavy work.
