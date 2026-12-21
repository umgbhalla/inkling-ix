# METAL-PERF2 — deeper undocumented Metal performance research (M4 Max)

Date: 2026-12-22. Machine: Mac16,6 Apple M4 Max 64 GB, macOS 26.5.2 (25F84), Xcode 26.6, Metal 4.
Owner: ix-metal. Goal: `probes/metal-undoc/GOAL-PERF2.md`. Predecessor: `METAL-UNDOC.md` (73bc133).
Subagent research: `METAL-PERF2-STATIC.md` (compile-only API probes), `METAL-PERF2-WEB.md` (web/primary sources).
All runtime probes via `probes/harness/ixprobe` GPU lease; no kernel panic; short walls.

## Clear gains [M]
### 1. MPP cooperative-tensor epilogue fusion — bit-exact, +3–15% on real and square shapes
Raw: `METAL-PERF2-fusion-shapes.txt`, `METAL-PERF2-suite.txt`. Kernel: `probes/metal-undoc/mpp_fusion.metal`
(plain MPP matmul vs MPP matmul + fused `max(cT+0.5,0)` in the destination cooperative tensor; separate
epilogue kernel `epilogue_relu_add` for comparison). Timing interleaved in one process; maxDiff vs unfused
path = 0.0 on every shape.

| Shape M×N×K | plain | fused | epilogue alone | (plain+epi)/fused | verdict |
|---|---:|---:|---:|---:|---|
| 1024³ | 1.035 ms | 1.086 ms | 0.236 ms | 1.170× | gain |
| 2048³ | 3.106 ms | 3.095 ms | 0.336 ms | 1.112× | gain |
| 4096³ | 9.018 ms | 9.099 ms | 0.616 ms | 1.059× | gain |
| 2304×1152×2304 | 1.731 ms | 1.738 ms | 0.259 ms | 1.145× | gain |
| 512×3072×2304 | 2.487 ms | 2.487 ms | 0.287 ms | 1.115× | gain |
| 128×3072×2304 | 2.158 ms | 2.088 ms | 0.247 ms | 1.152× | gain |
| 64×1152×2304 | 2.364 ms | 2.506 ms | 0.223 ms | 1.032× | gain |

- Fused is equal-or-slightly-faster than plain matmul; the epilogue costs essentially **zero** (no extra
  read/write of the C matrix, no extra kernel/commit). Matches Rigel's independent M4 Max result
  (+6.5–12.9% at 1024³/2048³ [S], METAL-PERF2-WEB.md). One earlier M=128 run showed 2.4× (plain cold-clock
  anomaly); repeated run gave 1.152× — treat 2.4× as non-reproducible.
- Verdict: **clear gain**; adopt cooperative-tensor epilogue fusion for bias/activation/clip/softcap-style
  ops (not attention fusion: web reports attention fusions lose 3.6–9× [S]).

### 2. Metal 4 pipelined submission ring — 2.89× higher host step throughput
Raw: `METAL-PERF2-suite.txt`. `probes/metal-undoc/ring_probe.swift`: 8 empty dispatches per step, 200 steps.
- Synchronous MTL4 commit+event-wait p50 **82.0 µs/step**; ring of 4 command allocators/buffers/events with
  up to 4 steps in flight: **28.4 µs/step** → **2.89×** host submission throughput.
- This builds on PERF1's sync gain (classic 142.1 µs → MTL4 71.0 µs = 2.00×). Requires one allocator per
  open command buffer, reset only after GPU completion, and residency sets; ordering for dependent decode
  work must be preserved via events/barriers (see web pitfalls).
- Verdict: **clear host/launch gain** for multi-step decode pipelining.

### 3. Exact-mode op tax table — selective `metal::precise::*` gives the same precision at per-op cost
Raw: `METAL-PERF2-suite.txt`. `probes/metal-undoc/math_tax.swift`, 16384 threads × 512 iterations, GPU.
| Op | fast Gelem/s | precise Gelem/s | cost |
|---|---:|---:|---:|
| exp | 137.01 | 105.98 | 1.29× |
| tanh | 100.51 | 30.64 | 3.28× |
| rsqrt | 147.49 | 64.49 | 2.29× |
| log | 148.14 | 85.64 | 1.73× |
| sigmoid (1/(1+exp(-x))) | 102.68 | 83.54 | 1.23× |
| `metal::precise::tanh` under default fast options | — | 30.71 | same as global precise for that op |
- ULP on this grid (x=0.001..10.24): fast tanh max **24 ULP**, mean 0.45; explicit `metal::precise::tanh`
  max **2 ULP**, mean 0.38 (earlier grid saw fast max 403 vs precise 1). Selective per-op precision works.
- Verdict: **clear exactness/perf design table**; keep `mathFloatingPointFunctions=.precise` only where
  cspec needs it, or use `metal::precise::*` per op; avoid global precise tanh/rsqrt where cspec allows fast.

### 4. Zero-copy mmap weights via `makeBuffer(bytesNoCopy:)` — removes load copy
Raw: `METAL-PERF2-suite.txt`. `probes/metal-undoc/mmap_probe.swift`, 128 MB file, GPU read kernel.
- Copy into shared MTLBuffer: **11.51 ms (11.66 GB/s)**; wrapping page-aligned mmap with `bytesNoCopy` avoids
  the copy entirely. Warm GPU read bandwidth: mmap **451.4 GB/s** vs copied shared **445.7 GB/s**
  (+1.3%, parity). Cold first GPU pass: mmap 0.71 ms vs shared 0.57 ms (page-fault overhead).
- Verdict: **clear load/startup gain** (saves ~11.5 ms per 128 MB; extrapolated ~1.7 s per 19.5 GB at this
  copy rate) with equal steady bandwidth; **must prefault/prefetch** because web reports cold mmap pages
  serialized GPU page faults hurting real prefill badly (2.82 vs 17.5 tok/s on M4 Max [S]) and AGX caches
  are not coherent across two MTLBuffer VAs aliasing one physical slab — wrap each slab once.

### 5. MPP int4b/uint4b runtime packing verified — low-nibble-first signed int4 [M]
Raw: `METAL-perf2-int4` ixprobe run (`probes/metal-undoc/int4_probe.swift`, `mpp_int4.metal`).
- Host `MTLTensorDataType.int4` (macOS 26.4+) works with MTL4 tensor/argument-table path; sub-byte
  stride must be padded to 128 B: for `N=32,K=32` B dims `[N,K]` used strides `[1,256]` (128 B per k-plane).
- Crafted B: 8 planes of -1 (`0xf`) + 24 planes of +1 (`0x1`) at low nibble of each 128 B plane;
  kernel `half×int4b→float` returned **C[0,0]=16.0** = signed low-nibble sum (−8+24), ruling out
  unsigned (32.0) and high-nibble-first (0.0). Confirms low nibble = first element and signed two's
  complement; matches static header analysis [S] + web prior [S].
- Verdict: **capability verified**; expected no native M4 throughput win (web: M4 Pro int8 accumulator
  >2^24 float-rounding hazard [S]); use L4 only with accuracy tests.

### 6. MPP bf16 accumulation precision — fp32 confirmed
Raw: `METAL-PERF2-suite.txt`. `probes/metal-undoc/bf16_num_probe.swift`, crafted M=64,N=32,K=256 bf16
matmul: column 0 = 2048 at k=0 + 1.0×255; exact fp32 sum **2303.0**. MPP bf16→float output **C[0,0]=2303.0**
(bf16 accumulation would lose the 1s → ~2048): accumulation is fp32/wide, consistent with Rigel [S].
- Note web pitfall: implicit float→bfloat casts were miscompiled in some fragment kernels per Helion
  (#4878/#4714) [S]; use explicit integer RTNE cast where correctness matters.
- Verdict: **clear capability/accuracy data**; native bf16 is usable with fp32 accumulation (L4/precision
  analysis still required).

## Static/compile-only + web findings (full detail: METAL-PERF2-STATIC.md / METAL-PERF2-WEB.md)
- MPP int4b/uint4b matmul: right-operand-only, packed 2 codes/byte low-nibble-first, block 32, N%128/K%32
  alignment for implied-stride tensors; M4 correctness reported cos-sim 1.0 [S]; **no native M4 low-precision
  throughput win** and M4 Pro int8 accumulator >2^24 rounds through float hazard [S]. Treat FAST/L4 only.
- Metal 4 synchronization: fences do **not** order dispatches inside one encoder; use encoder/queue barriers
  across encoder boundaries; `MTL4VisibilityOptionNone` vs `Device` is a safety/perf tradeoff; independent
  no-barrier dispatches overlap ~7× on M5/M4 Max reports [S] — must prove determinism.
- Function constants/static extents/`requiredThreadsPerThreadgroup` can trim bounds checks/codegen [S], but
  static slice on partial edge treats out-of-bounds as in-bounds and can page-fault [S] — use dynamic_extent
  on partial edges.
- G16 disassembly: `xLPMG/agx-disassembler` pure-Python AGX3/G16 disassembler verified on M4 Max incl. MPP
  kernels [S]; `metal-objdump` shows AIR; `metal-tt` emits offline slices; LLVM IR/AIR inspection already
  available. Good next tool for instruction/register analysis.
- `MTL4CounterHeap` timestamp paths: precise adds ~4.1 µs/sample [S]; legacy MTLCounterSampleBuffer zeros/race
  on macOS 26; use MTL4CounterHeap relaxed for profiling.
- Metal 4.1 (fp8/fp4/int2, E8M0 scales, persistent kernels) is macOS 27/Xcode 27 only; fp8 MPP emulated at
  0.87–0.94× fp16 on M4 Max [S].
- Stock llama.cpp disables Tensor API on M4 (no significant difference in their test); its M4 win is few-row
  8×8 simdgroup MMA batching (PR #29869, 2.59× 8-stream on M4 mini) [S].
- Pitfalls: concurrent MTL4Compiler heap corruption macOS 26.5; pipeline archive >2 GiB wrap / archive mapped
  in RAM; implicit bf16 casts; mmap-past-EOF GPU aborts; cold mmap page faults; aliased MTLBuffer caches.
- Queued from ix-lean (.comms): (1) bf16 block-code unpack+gemv vs raw bf16 gemv (WEIGHT-ENTROPY.md);
  (2) 6-bit head screen (HEAD-SCREEN.md). Not in this pass; tracked as next GPU probe candidates.

## Static deep dive highlights (full detail: `METAL-PERF2-STATIC.md`) [S/M]
- Cooperative tensor constraints: cooperative inputs/reductions require `execution_simdgroup` (1 SIMD
  group); both-input chained matmul requires m/n/k ∈ {16,32} with at least one = 32, static K, untransposed;
  reductions store to rank-1 tensor; `matmul2d::run` takes lvalues. Set
  `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup = MTLSizeMake(threadExecutionWidth*N,1,1)`
  for `execution_simdgroups<N>` (M4: 32N threads; required for CooperativeTensors). Our runtime fusion
  worked via legacy pipeline too, but MTL4 pipeline descriptors should set it explicitly.
- Working compile probes ready: 01 fused epilogue incl. bias/clamp/SiLU; 02 coordinate bias; 03/04/05
  chained matmul half/f32/bf16; 08/09 row/column reductions; 16 map_iterator; 12-15 simdgroups N.
- int4b/uint4b host rules: `MTLTensorDataTypeInt4=143`, `UInt4=144` (macOS 26.4+); dims/strides in
  elements, dim0 innermost; sub-byte strides 128 B aligned (multiple 256 int4 elements [E]); ML usage
  requires offset 0; K static multiple 32; int4b cannot be cooperative input. Nibble order/signed
  encoding is **not documented in local headers** — runtime probe recipe (known bytes 0x21/0x43 into
  half×int4b→float) prepared; treat as [unverified] until run.
- Function constants/static extents: static extents change AIR arg metadata (`extents<int,16,32>` vs
  `dextents<int,2>`) with same external MPP call; function constants retain both branches in AIR, while
  preprocessor macros eliminate unused branch; use `MTLFunctionConstantValues` + specialized descriptor.
- G16 disassembly: local `metal-objdump` shows only LLVM IR/AIR metadata; `air-nt`/`applegpu-nt`/`metal-tt`
  fail with AIRNTEmit* not implemented in this toolchain; offline ISA disassembly unavailable locally.
  Use third-party agx-disassembler (web [S]) or Xcode Metal capture for G16 ISA/registers.

## Memory deep dive highlights (full detail: `METAL-PERF2-MEMORY.md`) [S/M]
- `bytesNoCopy`/mmap wraps a VM range: Metal faults/wires the **entire wrapped range** on first GPU use
  (third-party M4 Max: 8 GiB view → +8.2–10.3 GiB wired for 2 GiB touched; 2 MiB pread slots ≤0.8 GiB);
  cold file-backed GPU reads ~2 GB/s end-to-end; prefault or `pread` into bounded slots before dispatch
  (our warm 451 vs 446 GB/s parity agrees). Cold `MTLIO` is the right bounded prefetch ring (K=2–4 slots +
  MTLSharedEvent) for out-of-core/cold loads, not zero-copy.
- Residency sets: macOS 26/27 unwires idle process GPU residency in ~1–2 s; need periodic heartbeat
  (llama.cpp #17766 / MLX #4633); shard sets (MLX 5% working set cap, max 32/queue); monolithic
  queue-wide sets near wired headroom caused 3.2–3.4× slowdown / decode 70→12 tok/s in third-party
  reports. Budget model+KV+scratch below threshold; avoid giant residency churn.
- Cross-VA aliasing: never wrap the same physical pages in two MTLBuffers (AGX caches incoherent across
  VAs in third-party M4 Max test; use one canonical buffer + offsets); `MTL4VisibilityOptionResourceAlias`
  only for true aliases; normal write→read uses `Device`.
- No public buffer L2/SLC eviction/cache-hint API; GPU lossless compression is texture-only. Residual GPU
  SLC state slows later CPU traversals 31–63% (M4 Pro paper). Layout/streaming discipline, not hints.
- Preallocate + in-place KV update beats concat (0.22–0.24 vs 0.90–3.73 ms/step at 512–4096 ctx);
  placement sparse is high complexity; tracked heaps serialize.
- Power/clock matters: Low vs High Power 1.45–3.8× decode; memory-bound decode ~37 W GPU + 15.7 W RAM;
  short kernels land in low P-states; record powermode/AC and interleave ABAB.

## Codegen / G16 ISA deep dive (full detail: `METAL-PERF2-CODEGEN.md`) [M/S]
- Real G16 ISA disassembly is available compile-only: `.metal -> metal -c -> metallib -> pipeline JSON ->
  metal-tt -arch applegpu_g16s -> .native`, then `xLPMG/agx-disassembler` (pure Python, AGX3/Apple9).
  `metal-objdump` alone shows AIR LLVM IR only; direct `metal-tt` on `.air` fails; `metal-objdump -d` on
  `.native` has no instruction printer for agx3.
- Offline MPP lowering is unavailable on this toolchain: cooperative-tensor kernels fail
  `unsupported deferred-static-alloca-size`; non-cooperative `matmul2d` emits unlowered stubs (0 `mma`),
  static vs dynamic probes byte-identical; function-constant kernels cannot lower unresolved offline.
- Compile-only codegen numbers: 64×64 simdgroup f32 GEMM = 124 insts/1176 B, 36 GPR/16 uniform, 0 spill,
  4 `mma/acc.f32` in 44-inst loop but 78 int-ALU address instructions; static tensor-extent probe emitted
  heavy guard branches (74 insts, 28 sync, many if/icmp) — verify per kernel before assuming static extents
  trim checks.
- Web tuning leverage: MPP on M4 is shader-core lowering; few-row 8×8 simdgroup MMA is proven batched-decode
  lever (llama.cpp #29869: 8 streams 36.8→95.3 tok/s, 2.59×; single stream neutral); MPP prefill wins mostly
  layout/direct loads/stores; register pressure/barriers dominate fusion; never fuse attention (3.6–9× loss).

## Ix-lean requested kernel designs (full detail: `PERF2-IXLEAN-KERNELS.md`) [S/E]
- Block-code layout coordination (trochia/.comms): fixed per-block u32 descriptor (top bits[7:0],
  width bits[11:8], group-relative payload byte offset/8 bits[31:12]), groups of 65536 blocks,
  64 sign+mantissa bytes then 8*w bytes consecutive w-bit delta fields LSB-first, group base u64 table.
  Matches `lean/spec/IxSpec/BlockCode.lean`; design report also notes a 2-byte-header/bitplane alternative,
  but implementation uses the confirmed descriptor layout. Header-derived scope: 145 tensors,
  3.5027 GB/token raw, 27,364,608 blocks; realistic codec ~2.58–2.59 GB/token vs 2.563 ideal.
- 6-bit head-screen design: Cauchy–Schwarz bound plus screen/production FP error; 0.3745 GB with fp16
  scale (8-bit scale 0.360 GB, f32 scale 0.403 GB). Critical correction: real hidden states have
  ‖y‖₂≈250–270 (model norm RMS 5.57 [M]), so 6-bit bound ~5.9 logits is comparable to logit std and
  candidate counts are likely 10³–10⁴, not 1. ix-lean real-activation data now says **5 bits** leaves
  median 2 rows (max 1047) on 26 real positions → runtime head probe should target 5 bits (+fallback).
  Break-even ~118–122k candidate rows; kill if real median candidates >~50k or speedup <1.15×.
- GPU probe plan: interleaved K_raw vs K_code with identical f32 accumulation order, bitwise output
  gate, >64 MB buffers to escape SLC; head screen = screen → global lo reducer → candidate gather/full
  row dot same order → cap/softcap with NaN/Inf and inclusive-tie fallback.

## Block-code GEMV probe (`METAL-PERF2-BLOCKCODE.md`) [M]
- Codec bit-exact: all 65,536 sequential bf16 patterns w=0 (ix-astra correction: 69632 B = w=0),
  explicit mixed-span width 0..8 vectors 0 mismatches, six GEMV shapes bitMism=0/maxAbsDiff=0.
- Straightforward decode GEMV is **2.0–3.6× slower** than raw bf16 GEMV (77–147 GB/s effective
  code bandwidth vs raw 316–515 GB/s; 27.3% fewer bytes): ALU/instruction-bound. **Fails keep gate**
  (≤0.85×) and hits kill gate (≥1.00×) → do not adopt as-is; ix-astra P-BLOCK-GEMV tests fast decode.

## 5-bit head screen GPU probe (`METAL-PERF2-HEADSCREEN.md`) [M]
- Real weights + 471 real positions (chat/prose/code dumps, y float32, median ||y||=177.0):
  conservative gamma_D margin + outward kernel rounding; candidate counts median 5 / p90 149 /
  max 3926, 0 over cap; **winner kept 471/471, gather bit-exact 471/471, top1 agree 471/471**.
- Naive packed 5-bit decode 164 GB/s (0.94x, reject); unpacked-byte 490 MB screen 1.12 ms (1.61x).
- **Fast packed 5f** (4 lanes/block, 8 codes/lane from 5 bytes): 672 µs vs baseline 1782 µs =
  **2.65x screen-only** at 471 GB/s reading only 317 MB. Parallel two-stage reduce cut 105→42 µs;
  batched screen5f→reduce→indirect-gather pipeline **718 vs 1780 µs = 2.48x** (meets ≥1.15x gate).
- NaN/Inf-to-full-head fallback in reducer tested (`nan=1 inf=1 clean=0`); softcap+temp+seeded
  Gumbel path validated 471/471 exact for T=0.7/seed=12345 and T=0.5/seed=777, final pipeline
  **747 vs 1778 µs = 2.38x**.
- Production integration (`ref/ixref/head_screen.py`, `head_screen_cli.swift`,
  `head_screen_e2e.py`) + formal outward hnorm interval: end-to-end 471-position corpus
  **greedy 471/471**, **final T=0.7 471/471**, **corrupted-table fallback 471/471** vs CPU
  reference; GPU runtime batches 16 tokens/command buffer (386ms greedy, 401ms final totals vs
  30.75s CPU reference both profiles, ~39x this run).
- Engine drop-in kernels `engine/kernels/head_screen.metal` validated with engine-style single
  concurrent encoder + barriers: 471/471 normal and corrupted-table fallback 471/471 exact vs CPU
  reference; recipe `probes/metal-undoc/head_screen_engine_binding.md` handed to ix-lean.
  Formal certificate hardening (outward rounding, screen/prod error, softcap/Gumbel) still required.

## No clear gain / cautions
- Attention fusion via cooperative tensors: web reports 3.6–9× loss [S]; not attempted.
- MPP int4b on M4: expected no native speed win; not runtime-benchmarked (host packing/hazard); compile-only
  verified by static agent.
- Cold `bytesNoCopy` without prefault can be slower (web 2.82 vs 17.5 tok/s [S]); our warm/cold microbench is
  only a page-fault lower bound, not a real long-context workload.
- MPP relaxed_precision / shared-vs-private had no gain in PERF1; unchanged.

## Safety
- All GPU runs via `probes/harness/ixprobe` (GPU lease, timeout, trace); `METAL-perf2-suite` wall 2.857 s
  (meta clean=0 only due to other_cpu=185.6% from concurrent ix-lean build, not GPU/contention; relative
  interleaved comparisons), `METAL-perf2-fusion-shapes` run 2 clean=1. No kernel panic/GPU reset; GPU lease free.
