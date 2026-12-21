# 13. Research gaps (specified)

Every item: the exact question, why it matters (what it blocks), what is known now and from where,
how to close it, what "done" looks like, and priority (P0 blocks the first correct run, P3 nice to have).

Tags: [M] measured on this Mac, [S] primary source read, [E] estimate, [search-summary] from a web-search summary with the source not opened, [unverified] stated by an agent or from memory.

Closing a gap: open a packet `R-<GAP-ID>`, put results in the packet card with tags, then update the spec file that depends on it and mark the gap closed here.

## Summary

| Priority | Count |
|---|---|
| P0 | 28 |
| P1 | 30 |
| P2 | 10 |
| P3 | 3 |
| Total | 71 |

Status after 2026-12-21 probe/research pass: **30 closed, 25 partial, 16 open** (results under `probes/results/`, packet cards under `packets/R-*.md`).

## Index

| Id | Priority | Question (short) |
|---|---|---|
| GAP-ANE-01 | P0 | What is the ANE peak throughput on this M4 Max for fp16 matmul and int8 matmul, at the s… |
| GAP-ANE-02 | P0 | What dispatch latency does one ANE call have (submit → complete), and how does it scale … |
| GAP-ANE-03 | P0 | Which ops and dtypes does the ANE support natively (matmul, gather, softmax, RMSNorm, ta… |
| GAP-ANE-04 | P1 | What are the ANE limits: max tensor dims, on-chip SRAM size, weight size per compiled pr… |
| GAP-ANE-05 | P1 | Can ANE inputs/outputs alias GPU buffers (IOSurface) with no copy, and what is the cross… |
| GAP-ANE-06 | P1 | What exact numerics does the ANE use (fp16 accumulate? fp32 accumulate? rounding mode)? |
| GAP-ANE-07 | P1 | What does the private path (_ANEClient, _ANECompiler, Espresso e5rt) give beyond public … |
| GAP-ANE-08 | P2 | How long does ANE compilation take for a layer-sized graph, and can compiled programs be… |
| GAP-SME-01 | P1 | What is SME2 peak throughput on this M4 Max for fp32, bf16→fp32, fp16→fp32 and int8→int3… |
| GAP-SME-02 | P2 | How many SME units exist (one per cluster?) and what does streaming-mode entry/exit cost? |
| GAP-SME-03 | P2 | Can SME2 reproduce cspec rounding exactly (fp32 accumulation order, bf16 RNE)? |
| GAP-CPU-04 | P1 | How fast is the plain-CPU fp64 and C-mode reference (layer-streamed) on 12 P-cores? |
| GAP-GPU-01 | P0 | Real sustained DRAM bandwidth for read, write, copy across buffer sizes 64 KB to 16 GB. |
| GAP-GPU-02 | P1 | Size and behaviour of the system-level cache (SLC) on M4 Max. |
| GAP-GPU-03 | P0 | Is bf16 simdgroup-matrix math native on M4 or emulated, and what are fp16 vs bf16 peaks? |
| GAP-GPU-04 | P1 | What does the Metal 4 tensor API / Metal Performance Primitives accelerate on M4 (no M5 … |
| GAP-GPU-05 | P0 | Barrier, dispatch and command-buffer commit→complete latency. |
| GAP-GPU-06 | P0 | macOS GPU watchdog: longest command buffer before the system kills it, with display on a… |
| GAP-GPU-07 | P0 | Float behaviour of Metal on M4: denormal flush, fma contraction, fast-math defaults, pre… |
| GAP-GPU-08 | P0 | Are simdgroup-matrix results deterministic and row-independent (output row r depends onl… |
| GAP-GPU-09 | P1 | Threadgroup memory size, max threads, occupancy rules on M4 Max. |
| GAP-GPU-10 | P3 | What machine code does the Metal compiler emit for our kernels (G16 ISA)? |
| GAP-GPU-11 | P0 | objc2-metal (Rust bindings) coverage of Metal 4: MTL4CommandQueue, argument tables, resi… |
| GAP-GPU-12 | P0 | GPU-wired memory cap at default iogpu.wired_limit_mb=0: exact bytes. |
| GAP-CO-01 | P0 | How much does each unit (GPU, CPU-SME2, ANE) slow the others when running at the same ti… |
| GAP-CO-02 | P1 | Cross-unit sync latency (GPU→CPU event, CPU→GPU, ANE↔GPU). |
| GAP-CO-03 | P1 | Power/thermal limits when all units run: does the GPU clock drop when CPU or ANE load ri… |
| GAP-MOD-01 | P0 | Is refmath.md exactly right? Every equation checked against SGLang source line by line. |
| GAP-MOD-02 | P0 | NVFP4 nibble order, E4M3 scale layout, per-tensor amax and outer_scale_denominator seman… |
| GAP-MOD-03 | P0 | MXFP8 (layers 20–23) scale layout and dtype. |
| GAP-MOD-04 | P0 | BOS handling, tokenizer edge cases (tiktoken vs tokenizer.json), special tokens in Base. |
| GAP-MOD-05 | P0 | Short-conv dtype, state layout and index convention (static_w row order; weight_proj inp… |
| GAP-MOD-06 | P0 | Attention residual details: block boundaries, normalize-values, output_query, cross-pass… |
| GAP-MOD-07 | P0 | Do llama.cpp (ggml-org GGUF) and MLX (mlx-lm PR #2086) load the BASE checkpoint and run … |
| GAP-MOD-08 | P1 | Does an official reference (HF transformers modeling code for inkling2_loop) exist and r… |
| GAP-MOD-09 | P1 | Numerics of the official SGLang path (W4A4 activation quantisation per backend, reductio… |
| GAP-MOD-10 | P3 | Vision tower behaviour on Base. |
| GAP-GF-01 | P0 | Full content of the Goodfire post incl. appendix, every figure, every dataset and setting. |
| GAP-GF-02 | P0 | Did Goodfire release code, data, SAEs or lens weights? |
| GAP-GF-03 | P1 | Which model (instruct vs base), which prompts, how many tokens, which truncation? |
| GAP-VER-01 | P1 | Can Anneal be installed and produce a receipt on this Mac (or needs x86_64 Linux VM)? |
| GAP-VER-02 | P1 | Which Rust subset does Anneal accept in practice (structs, slices, loops, indexing)? |
| GAP-VER-03 | P1 | Do FloatLib, TorchLean, TensorLean, VeriTile exist as described, build on Lean v4.37.0, … |
| GAP-VER-04 | P1 | Lean + Mathlib build time and disk on this Mac. |
| GAP-VER-05 | P2 | Real difficulty of each spec/04 theorem. |
| GAP-VER-06 | P2 | Alternatives for host proofs if Anneal fails: Verus, Kani, Aeneas/Charon→Lean, Creusot —… |
| GAP-SPD-01 | P1 | Acceptance rate of n-gram / suffix drafting on Base for code, prose, long-doc continuati… |
| GAP-SPD-02 | P2 | Acceptance of the instruct DSpark head on Base hidden states. |
| GAP-SPD-03 | P2 | Acceptance of a 2-pass self-draft (Base trained for 3). |
| GAP-SPD-04 | P1 | Real cost of verifying k tokens on MoE (expert union size). |
| GAP-PRV-01 | P1 | Inventory of classes/symbols in AppleNeuralEngine, ANECompiler, Espresso, AGXGPURawCount… |
| GAP-PRV-02 | P1 | Which IOReport channels exist on M4 Max / macOS 26.5.2 (GPU/CPU/ANE/DRAM energy, bandwid… |
| GAP-PRV-03 | P2 | AGXGPURawCounter / Metal counter sets: what per-kernel counters are readable? |
| GAP-PERF-01 | P0 | Measured tok/s and TTFT of llama.cpp and MLX for Inkling-2-Mini(-Base) on this Mac over … |
| GAP-PERF-02 | P1 | Sustained vs burst performance on battery and AC, display on/off. |
| GAP-PERF-03 | P0 | Is the byte model right? Dense bf16 2.72 GB + experts 1.84 GB + unembed 0.92 GB per token. |
| GAP-DAT-01 | P0 | Which fixed corpus and prompt set for accuracy (perplexity, KL, top-1) on a Base model? |
| GAP-DAT-02 | P1 | Capability evals suitable for a Base model (few-shot) to gate FAST modes. |
| GAP-DAT-03 | P2 | Licences: model (Apache-2.0 [S]), SGLang vendored code (Apache-2.0), any Lean libraries,… |
| GAP-SRC-01 | P3 | Inkling 2 Mini benchmark numbers (Artificial Analysis, MindStudio, llm-stats) conflict. |
| GAP-SRC-02 | P2 | FlashAttention-4, FP4 attention, looped-KV papers, spec-decode studies: read only via su… |
| GAP-REV-01 | P1 | The 98K-character agent plan (docs/research/PLAN_FINAL.md) not fully read by me. |
| GAP-INF-01 | P1 | Does mbx (mr-boxington) work with this workspace layout and many worktrees on macOS? |
| GAP-INF-02 | P1 | Disk budget: weights 19.5 GB + repack + captures + Lean/Mathlib + per-worktree targets v… |
| GAP-INF-03 | P1 | How many agents can run at once on this Mac without starving GPU/memory leases? |
| GAP-COM-01 | P0 | Traps found by other engines' bug trackers |
| GAP-COM-02 | P0 | Does transformers ship Inkling2Loop; does it load Base |
| GAP-COM-03 | P0 | What others achieved on Macs already |
| GAP-COM-04 | P0 | Community findings on the loop |
| GAP-COM-05 | P1 | Anneal defects affecting us |
| GAP-COM-06 | P1 | Source families never checked |

## A. Neural Engine (NPU)

### GAP-ANE-01 (P0)
- **Question:** What is the ANE peak throughput on this M4 Max for fp16 matmul and int8 matmul, at the shapes this model uses (2304×1152, 2304×3072, batch 1..512)?
- **Why it matters:** Decides whether the ANE can take prefill or a draft model at all (ix-device placement, spec/05 search space).
- **Known now:** Apple marketing figure for M4 ANE ≈ 38 TOPS int8 [from memory, unverified]; no measurement on M4 Max.
- **How to close:** Probe P-ANE: compile single-matmul graphs via Core ML (public) and via _ANEClient (private); time 1000 runs; sweep shapes and batch.
- **Done when:** Table of TFLOPS/TOPS per shape × dtype × API path, n ≥ 5, [M].
- **Status:** partial — light Core ML probe [M]: ANE present (1 unit, 16 cores, h16g); fp16 matmul K=2304,N=1152: 1.153 ms ALL (~5.3 TFLOPS), K=2304,N=3072: 6.86 ms ALL (~6.34 TFLOPS) / 6.56 ms CPU_AND_NE (~6.64); compute plan prefers ANE for M>=128, CPU for M<=64 and decode M=1. Full shape/dtype sweep still open. See probes/results/ANE.md.

### GAP-ANE-02 (P0)
- **Question:** What dispatch latency does one ANE call have (submit → complete), and how does it scale with graph size?
- **Why it matters:** Decode is 48 visits × several ops per token; if a call costs ~ms the ANE is useless for decode, only for prefill/drafting.
- **Known now:** Unknown.
- **How to close:** Probe: empty/tiny graph round trip, both API paths, 10K samples, p50/p99.
- **Done when:** Latency distribution [M].
- **Status:** partial — light timing only: M=1 shapes CPU-routed 0.038-0.136 ms p50; isolated ANE dispatch latency distribution (10K samples) still open. See probes/results/ANE.md.

### GAP-ANE-03 (P0)
- **Question:** Which ops and dtypes does the ANE support natively (matmul, gather, softmax, RMSNorm, tanh, sigmoid, conv1d, top-k), and which fall back to CPU/GPU?
- **Why it matters:** Model has MoE gather, top-8 routing, softcaps, short conv, L2 clip; unsupported ops force round trips.
- **Known now:** maderix wiki reportedly says some elementwise ops fall back to CPU [search-summary].
- **How to close:** Read ANE architecture paper (arXiv 2606.22283), maderix/ANE wiki, ANEForge; then compile one graph per op and inspect the Core ML compute-unit report / private compiler output.
- **Done when:** Op × dtype support matrix with source per cell.
- **Status:** partial — symbol/capability inventory done; op x dtype support matrix and fallback report not yet measured. See probes/results/ANE.md and PRV-01.md.

### GAP-ANE-04 (P1)
- **Question:** What are the ANE limits: max tensor dims, on-chip SRAM size, weight size per compiled program, number of programs resident?
- **Why it matters:** 26 GB of weights cannot all live on the ANE; need to know what fits (a draft model? one layer?).
- **Known now:** Unknown.
- **How to close:** Primary sources (arXiv 2606.22283, Orion 2603.06728), then binary search on compiled model size until failure.
- **Done when:** Limits table [S]+[M].
- **Status:** partial — device info: 1 ANE, 16 cores, h16g; limits (max tensor dims, SRAM, weight size, resident programs) still open. See probes/results/ANE.md.

### GAP-ANE-05 (P1)
- **Question:** Can ANE inputs/outputs alias GPU buffers (IOSurface) with no copy, and what is the cross-unit sync cost?
- **Why it matters:** Hybrid GPU+ANE plans are only worth it if handoff is cheap.
- **Known now:** Unknown.
- **How to close:** Prototype: IOSurface-backed MTLBuffer and ANE input; measure handoff latency and correctness.
- **Done when:** Handoff latency [M] + working sample.
- **Status:** open — not probed (IOSurface/Metal-buffer aliasing and handoff latency still open).

### GAP-ANE-06 (P1)
- **Question:** What exact numerics does the ANE use (fp16 accumulate? fp32 accumulate? rounding mode)?
- **Why it matters:** Decides ladder level: drafter-only (L2) vs FAST (L4); exact mode impossible unless bit-matching cspec.
- **Known now:** Assumed fp16-only [unverified].
- **How to close:** Feed crafted inputs whose results differ by accumulation precision; compare to CPU emulation.
- **Done when:** Numerics description [M].
- **Status:** open — not probed (ANE numerics still open).

### GAP-ANE-07 (P1)
- **Question:** What does the private path (_ANEClient, _ANECompiler, Espresso e5rt) give beyond public Core ML: custom graphs, weight updates without recompile, lower latency?
- **Why it matters:** Decides whether the private track is worth its fragility.
- **Known now:** Prior projects claim custom graphs and training via private APIs [search-summary].
- **How to close:** Read maderix/ANE, mweinbach/ane, Orion, ANEForge code; class-dump the frameworks (read-only).
- **Done when:** Capability comparison table, each row with source.
- **Status:** partial — capability table built from symbol inventory: private path adds _ANECCompile*, in-memory MIL models, IOSurface/Metal-buffer aliasing, shared events/chaining, mutable weights, QoS/perf stats; e5rt exposes 292 symbols. Private track remains behind private-apple; no private calls beyond read-only _ANEDeviceInfo. See probes/results/ANE.md.

### GAP-ANE-08 (P2)
- **Question:** How long does ANE compilation take for a layer-sized graph, and can compiled programs be cached across runs?
- **Why it matters:** Cold start and re-planning cost.
- **Known now:** Unknown.
- **How to close:** Time compile for 1, 6, 24-layer graphs; check on-disk cache behaviour.
- **Done when:** Compile times [M], cache yes/no.
- **Status:** partial — compile/cache timing not measured; Core ML/coremlcompiler toolchain available (coremltools 9.0 in temp venv). See probes/results/ANE.md.

## B. CPU / SME2

### GAP-SME-01 (P1)
- **Question:** What is SME2 peak throughput on this M4 Max for fp32, bf16→fp32, fp16→fp32 and int8→int32 outer products, per P-core cluster?
- **Why it matters:** Decides whether CPU can share prefill or run the drafter in exact mode.
- **Known now:** SME, SME2, B16F32, F16F32, I8I32 present [M sysctl]; one study says M4 SME is fast mainly in fp32 (~2.3 TFLOPS on iPad M4) [search-summary].
- **How to close:** Microbenchmark FMOPA variants, 1..12 threads, inspect scaling per cluster.
- **Done when:** Throughput table per dtype × threads [M].
- **Status:** closed — SME2 measured [M] (SVL 64 B, 4-tile FMOPA/ BFMOPA/SMOPA): 1 thread f32 1.95 / f16 3.96 / bf16 3.98 TFLOPS / int8 15.90 TOPS; 12 threads ~4.05 / 8.21 / 8.10 TFLOPS / 33.54 TOPS; scaling saturates at ~2x single thread. See probes/results/SME.md.

### GAP-SME-02 (P2)
- **Question:** How many SME units exist (one per cluster?) and what does streaming-mode entry/exit cost?
- **Why it matters:** Thread placement and whether short ops are worth SME at all.
- **Known now:** Unknown.
- **How to close:** Scaling test across cores in same vs different clusters; time smstart/smstop loops.
- **Done when:** Unit count inference + switch cost [M].
- **Status:** closed — 2 SME units inferred (one per 6-core P cluster; 2x saturation across up to 12 threads). Switch cost: smstart/smstop sm 11.51 ns, za 7.40 ns, sm+za+zero 16.33 ns. See probes/results/SME.md.

### GAP-SME-03 (P2)
- **Question:** Can SME2 reproduce cspec rounding exactly (fp32 accumulation order, bf16 RNE)?
- **Why it matters:** Only then may CPU run ops in exact mode.
- **Known now:** Unknown.
- **How to close:** Implement one cspec op on SME2; compare bitwise with ix-ref C on vectors.
- **Done when:** Bitwise yes/no per op [M].
- **Status:** open — not tested; needs ix-ref cspec ops and bitwise vectors. Notes: B16F32/F16F32/I8I32 native, F16F16/B16B16 absent. See probes/results/SME.md.

### GAP-CPU-04 (P1)
- **Question:** How fast is the plain-CPU fp64 and C-mode reference (layer-streamed) on 12 P-cores?
- **Why it matters:** Sets how many golden vectors and baseline runs are affordable.
- **Known now:** Unknown; plan guessed "a few hundred tok/s teacher-forced" [E].
- **How to close:** Measure after T-REF lands.
- **Done when:** tok/s per profile [M].
- **Status:** open — not measured; T-REF has not landed. Proxy only: 12-thread scalar read loop ~59.6 GB/s [M]. See probes/results/SME.md.

## C. GPU

### GAP-GPU-01 (P0)
- **Question:** Real sustained DRAM bandwidth for read, write, copy across buffer sizes 64 KB to 16 GB.
- **Why it matters:** Every speed estimate in spec/01 and spec/05 divides by this number.
- **Known now:** 546 GB/s is Apple spec [S]; plan used 480 GB/s [E].
- **How to close:** Probe P-BW.
- **Done when:** Curve [M], repeat within 3%.
- **Status:** closed — Measured [M]: sustained DRAM read ~475-523 GB/s (1-16 GB), copy ~436-440 GB/s, write ~393-410 GB/s up to 4 GB; 16 MB peak 725/729/895 GB/s; repeatability within ~3%. See probes/results/GPU.md.

### GAP-GPU-02 (P1)
- **Question:** Size and behaviour of the system-level cache (SLC) on M4 Max.
- **Why it matters:** Whether small hot tensors (router, controllers, norms) can stay cache-resident; affects kernel ordering.
- **Known now:** Unknown.
- **How to close:** Knee in P-BW curve; read primary sources if any.
- **Done when:** SLC size estimate with method [M].
- **Status:** closed — SLC knee measured [M]: read peaks 827 GB/s at 32 MB then drops to 601 GB/s at 48 MB; copy peaks 904 GB/s at 20 MB then 699 at 24 MB / 525 at 32 MB -> SLC capacity estimate ~32-48 MB. See probes/results/GPU.md.

### GAP-GPU-03 (P0)
- **Question:** Is bf16 simdgroup-matrix math native on M4 or emulated, and what are fp16 vs bf16 peaks?
- **Why it matters:** Prefill speed and D3 decision (bf16 vs half MMA inputs).
- **Known now:** Unknown.
- **How to close:** Probe P-MMA for each dtype.
- **Done when:** Peak TFLOPS per dtype [M].
- **Status:** closed — No bf16 MSL type on M4 (bfloat16 incomplete, __HAVE_BFLOAT__ undefined); bf16 must be emulated. simdgroup_matrix peak [M]: half 14.98 TFLOPS, float 14.98 TFLOPS (8x8x8 fp32 GEMM max err 6.2e-6 vs fp64). See probes/results/GPU.md.

### GAP-GPU-04 (P1)
- **Question:** What does the Metal 4 tensor API / Metal Performance Primitives accelerate on M4 (no M5 neural accelerators)?
- **Why it matters:** Whether to use it or write simdgroup kernels.
- **Known now:** Search-summary says M5 tensor cores are the big lever; M4 unknown.
- **How to close:** Read Apple Metal 4 docs; benchmark MPP matmul vs hand kernel.
- **Done when:** Decision table with numbers [M]+[S].
- **Status:** closed — Metal 4 tensor/argument-table/residency-set API works on M4; MPP matmul2d compiles and runs via MTL4; half->f32 peak 13.93 TFLOPS (1024^3), 12.70 (4096^3), comparable to hand simdgroup 15.0 -> no extra M4 acceleration; decision: hand kernels for exactness, MPP optional. See probes/results/GPU.md.

### GAP-GPU-05 (P0)
- **Question:** Barrier, dispatch and command-buffer commit→complete latency.
- **Why it matters:** ~365 barrier groups per token [E] × latency = big part of decode time.
- **Known now:** Plan assumed ~5 µs per group [E].
- **How to close:** Probe P-BAR.
- **Done when:** Latency distribution [M].
- **Status:** closed — Measured [M]: empty dispatch 0.68-0.85 us GPU (1 group), 12.83 us for 2048x256 grid; dispatch+memoryBarrier 0.68 us; single commit->complete p50 72.0 us / p99 123.0 us; MTLSharedEvent CPU<->GPU roundtrip p50 70.9 us. Chain work in one command buffer. See probes/results/GPU.md.

### GAP-GPU-06 (P0)
- **Question:** macOS GPU watchdog: longest command buffer before the system kills it, with display on and off.
- **Why it matters:** Long prefill and 512K runs must be chunked under it.
- **Known now:** Unknown.
- **How to close:** Probe P-WD with growing busy kernels.
- **Done when:** Limit [M] per display state.
- **Status:** closed — No watchdog kill observed [M]: busy compute kernel completed at 63.6 s with display asleep (targets up to 120 s, err=nil) and 18.0 s with display on. Lower bound only; exact maximum not reached. See probes/results/GPU.md.

### GAP-GPU-07 (P0)
- **Question:** Float behaviour of Metal on M4: denormal flush, fma contraction, fast-math defaults, precision of exp/tanh/rsqrt intrinsics, determinism of simd_sum order.
- **Why it matters:** cspec must match it or override it; bit-exactness depends on all of these.
- **Known now:** Unknown.
- **How to close:** Crafted-input kernels vs CPU reference; compile with and without fast math.
- **Done when:** Behaviour table [M].
- **Status:** closed — Measured [M]: fp32 denormals preserved; mul+add contracted to FMA 1024/1024 for safe/relaxed/fast mathMode (no effect measured); ULP: exp max 6, log max 3, sin max 2, rsqrt max 1, tanh max 403 and tanh(<=1e-10)=0; simd_sum deterministic across lanes (order unproven). See probes/results/GPU.md.

### GAP-GPU-08 (P0)
- **Question:** Are simdgroup-matrix results deterministic and row-independent (output row r depends only on input row r)?
- **Why it matters:** Theorem R2 assumes it; batch invariance depends on it.
- **Known now:** Assumed [E].
- **How to close:** Randomized test: vary other rows, check row r bits.
- **Done when:** Yes/no [M].
- **Status:** partial — float simdgroup_matrix 8x8x8: row-0 bits invariant across 20 random changes to rows 1-7; repeated runs bit-identical [M]. Half path still to test. See probes/results/GPU.md.

### GAP-GPU-09 (P1)
- **Question:** Threadgroup memory size, max threads, occupancy rules on M4 Max.
- **Why it matters:** Tile-size search space.
- **Known now:** Unknown for M4 specifically.
- **How to close:** Query device properties; read Metal feature set tables.
- **Done when:** Table [S]+[M].
- **Status:** closed — Measured [M]: maxTotalThreadsPerThreadgroup 1024, execution width 32, threadgroup memory 32 KiB, maxBufferLength 38.88 GiB, recommendedMaxWorkingSetSize 51.84 GiB, argument buffers tier 2, RW texture support 2, only timestamp counter set; apple7..9/mac2/metal3/metal4 true. See probes/results/GPU.md.

### GAP-GPU-10 (P3)
- **Question:** What machine code does the Metal compiler emit for our kernels (G16 ISA)?
- **Why it matters:** Hand-tuning without seeing output is guesswork.
- **Known now:** G13 (M1) disassembler exists (dougallj/applegpu); G16 undocumented [search-summary].
- **How to close:** Extract compiled binaries from binary archives; try applegpu; document what is decodable.
- **Done when:** Feasibility report.
- **Status:** open — only AIR inspected (air.simdgroup_matrix_8x8_multiply_accumulate...); no G16 disassembler; feasibility report still open. See probes/results/GPU.md.

### GAP-GPU-11 (P0)
- **Question:** objc2-metal (Rust bindings) coverage of Metal 4: MTL4CommandQueue, argument tables, residency sets, binary archives.
- **Why it matters:** Host crate choice for ix-metal.
- **Known now:** Unknown.
- **How to close:** Read crate source/docs; compile a probe.
- **Done when:** Coverage list + gaps.
- **Status:** closed — objc2-metal 0.3.2 covers all Metal 4 areas (MTL4CommandQueue, argument tables, residency sets, binary archives, command buffers/encoders, compiler, ML/counters); Rust probe ran on M4 Max (supportsFamily Metal4 true). See probes/results/GPU-11.md.

### GAP-GPU-12 (P0)
- **Question:** GPU-wired memory cap at default iogpu.wired_limit_mb=0: exact bytes.
- **Why it matters:** Memory budget for weights + KV + captures.
- **Known now:** "~75% of RAM" is folklore [E].
- **How to close:** Allocate-until-fail probe.
- **Done when:** Cap in bytes [M].
- **Status:** partial — Defaults wired_limit_mb=0; recommendedMaxWorkingSetSize=55,662,788,608 B (51.84 GiB = 81% of 64 GiB); maxBufferLength=41,747,087,360 B. Lazy allocation 60 GiB and GPU-touched sequential 56 GiB succeeded (severe memory pressure, no error); hard simultaneous wired cap not isolated. See probes/results/GPU.md.

## D. Shared memory and co-execution

### GAP-CO-01 (P0)
- **Question:** How much does each unit (GPU, CPU-SME2, ANE) slow the others when running at the same time?
- **Why it matters:** Hybrid plans can be slower than GPU-only if they fight for bandwidth.
- **Known now:** No data.
- **How to close:** Run each probe alone and in pairs/triples; record slowdown matrix.
- **Done when:** 3×3 slowdown matrix [M].
- **Status:** partial — Measured [M]: GPU read alone 482.0 GB/s vs 478.8 with 12 CPU FMA-spin (+0.67% time) and 503.9 with 12 CPU mem-load (no slowdown); GPU half MMA 15.56 vs 15.52 TFLOPS with 12-thread SME f16 load, SME 8.36 vs 8.37 TFLOPS -> GPU<->CPU-SME no measurable slowdown. ANE pairs and saturating-load 3x3 matrix still open. See probes/results/CO.md.

### GAP-CO-02 (P1)
- **Question:** Cross-unit sync latency (GPU→CPU event, CPU→GPU, ANE↔GPU).
- **Why it matters:** Run-ahead depth and whether fine-grained handoff is possible.
- **Known now:** Unknown.
- **How to close:** Ping-pong probes.
- **Done when:** Latencies [M].
- **Status:** partial — Measured [M]: CPU<->GPU MTLSharedEvent roundtrip p50 70.9 us / p90 96.9 / p99 130.1 us; commit->complete p50 72.0 us; in-encoder dispatch+barrier 0.68 us; shared-memory spin flag probe failed (ack=0). ANE<->GPU sync still open. See probes/results/CO.md.

### GAP-CO-03 (P1)
- **Question:** Power/thermal limits when all units run: does the GPU clock drop when CPU or ANE load rises?
- **Why it matters:** Laptop; sustained numbers matter more than burst.
- **Known now:** Unknown.
- **How to close:** IOReport power + clocks during co-execution runs.
- **Done when:** Curves [M].
- **Status:** partial — IOReport Energy Model works without sudo (ANE 4171 mJ, CPU 2282 mJ, GPU 156 mJ, DRAM 1408 mJ under ~1.6 s ANE load [M]); clean 30 s AC GPU MMA sustained 15.56 TFLOPS with no throttling [M]. All-units co-load + clock/energy curves still open. See probes/results/CO.md and PRV-02.md.

## E. Model correctness

### GAP-MOD-01 (P0)
- **Question:** Is refmath.md exactly right? Every equation checked against SGLang source line by line.
- **Why it matters:** It is the spec for kernels and proofs; one wrong equation poisons everything.
- **Known now:** Written by an agent; spot-checked; red-team errata listed in PLAN_FINAL §2 (dispositions §16), not folded in.
- **How to close:** Packet: line-by-line audit with file:line citations; fold errata; second independent audit.
- **Done when:** refmath v1.1 with every equation cited and two sign-offs.
- **Status:** partial — Line-by-line audit vs SGLang head ffc106df done [S]; 6 errata found (L23 router K-groups false; controller K=4608 5 groups + tokens<=4096 split; Q2 fdiv/fmul/rcp + pairwise error tree; Q3 scale association + SM120 double rounding; X1 MXFP8 scales not row-replicated; X2 raw=amax*(1/448) + rcp) not yet folded into refmath v1.1; second sign-off pending. See probes/results/MOD-01.md.

### GAP-MOD-02 (P0)
- **Question:** NVFP4 nibble order, E4M3 scale layout, per-tensor amax and outer_scale_denominator semantics.
- **Why it matters:** Wrong decode = garbage weights.
- **Known now:** Unresolved.
- **How to close:** Read SGLang/ModelOpt dequant code; decode a tensor and compare to MLX/llama.cpp dequant.
- **Done when:** Decode function + cross-check [M].
- **Status:** closed — NVFP4 layout verified [M+S]: low nibble = even k (SGLang PTX pack + llama.cpp); weights U8 packed, scales F8E4M3 [E,N,K/16], amax F32[128], outer_scale_denominator F32[1]=2688.0 measured; dequant/combined scale formula recorded. See probes/results/MOD-02.md.

### GAP-MOD-03 (P0)
- **Question:** MXFP8 (layers 20–23) scale layout and dtype.
- **Why it matters:** Same.
- **Known now:** Unresolved.
- **How to close:** Same method.
- **Done when:** Same.
- **Status:** closed — MXFP8 verified [M]: weights F8E4M3, scales U8 [E,N,K/32] per-row per-32-K-block UE8M0; actual bytes show all 2304 rows unique per expert, NOT replicated across 32 rows despite config [32,32]; no amax/denominator. See probes/results/MOD-03.md.

### GAP-MOD-04 (P0)
- **Question:** BOS handling, tokenizer edge cases (tiktoken vs tokenizer.json), special tokens in Base.
- **Why it matters:** Wrong first token shifts everything.
- **Known now:** Special tokens listed [M tokenizer_config]; BOS behaviour unknown.
- **How to close:** Compare HF tokenizer vs tiktoken on 10K docs; check SGLang request path.
- **Done when:** Parity report.
- **Status:** partial — Tokenizer [M]: byte-level BPE, 199,998 base + 60 added specials, no BOS/add_bos_token; tml vs tiktoken 0 mismatches over 231 samples / 394,593 chars incl 100 FineWeb docs; HF differs only on literal special-token strings; 3 tml reserved names differ; full 10K-doc sweep + SGLang raw-completions path still open. See probes/results/MOD-04.md.

### GAP-MOD-05 (P0)
- **Question:** Short-conv dtype, state layout and index convention (static_w row order; weight_proj input-dependence).
- **Why it matters:** Off-by-one in conv = silent drift.
- **Known now:** Flagged as ambiguous in refmath.
- **How to close:** Read inkling2_sconv.py, sconv.py; test against dumps.
- **Done when:** Resolved convention with citation.
- **Status:** closed — Resolved with SGLang citations [S]: static lag3->0 then residual x 5^-1/2; dynamic lag0=current mul then fma lags1-3, +residual x 1/3; state [slot,3,channels] oldest->newest, after t = (x-2,x-1,xt); slot0 excluded. See probes/results/MOD-01.md.

### GAP-MOD-06 (P0)
- **Question:** Attention residual details: block boundaries, normalize-values, output_query, cross-pass queries usage per pass.
- **Why it matters:** Core of the Goodfire decomposition.
- **Known now:** Partly from Goodfire text + SGLang; not independently verified.
- **How to close:** Read inkling2_attn_res kernel source + Goodfire appendix.
- **Done when:** Equations confirmed with citations.
- **Status:** closed — AR equations, block boundary every 6 layers, boundary/non-boundary MLP input, output query, cross-pass bank/query order verified [S]; caveat prefill cute.math.rsqrt exactness unverified. See probes/results/MOD-01.md.

### GAP-MOD-07 (P0)
- **Question:** Do llama.cpp (ggml-org GGUF) and MLX (mlx-lm PR #2086) load the BASE checkpoint and run 3 passes correctly?
- **Why it matters:** They are baseline B2 and the provisional microscope.
- **Known now:** Ports exist for instruct [M HF search]; Base untested; MLX PR unmerged [per plan].
- **How to close:** Try both; compare logits between them.
- **Done when:** Loads yes/no + logit agreement [M].
- **Status:** partial — Local llama.cpp 1.2.0 build 13368 supports inkling2/inkling2_loop; Base convertible in code but only instruct GGUF published; MLX PR #2086 still open and validates only instruct; Base not loaded/run (no 19.5 GB download). See probes/results/MOD-07-08.md.

### GAP-MOD-08 (P1)
- **Question:** Does an official reference (HF transformers modeling code for inkling2_loop) exist and run on CPU?
- **Why it matters:** A third independent reference for cross-checking.
- **Known now:** config says AutoModelForMultimodalLM, library transformers [M]; whether the class is in a transformers release: unknown.
- **How to close:** Check transformers repo/releases.
- **Done when:** Yes/no + version.
- **Status:** closed — transformers 5.27.1 ships built-in inkling2_loop; synthetic tiny CPU forward succeeded (3.08M params, finite logits) [M]; full Base load not run. See probes/results/MOD-07-08.md.

### GAP-MOD-09 (P1)
- **Question:** Numerics of the official SGLang path (W4A4 activation quantisation per backend, reduction trees per GPU arch).
- **Why it matters:** Defines the gap we can only measure (C-mode vs official).
- **Known now:** Partly read by red team (MOE:404-414 etc.) [S].
- **How to close:** Read all MoE/linear backends; pick the CUDA-day backend.
- **Done when:** Profile-S description.
- **Status:** closed — Profile-S path pinned [S]: B200/SM100 FA4 + NVFP4 routed_quant.cuh/CuTe tcgen05 GEMM + MXFP8 Triton tl.dot_scaled(fast_math=True); SM120 FlashInfer/CUTLASS BF16 raw accumulators; SM90 Marlin; inner MMA order unknown. See probes/results/MOD-09.md.

### GAP-MOD-10 (P3)
- **Question:** Vision tower behaviour on Base.
- **Why it matters:** Out of scope v1, but Base is image-text; image prompts may matter later.
- **Known now:** Ignored.
- **How to close:** Defer; read inkling2_vision.py when needed.
- **Done when:** —
- **Status:** open — deferred (vision out of scope v1).

## F. Goodfire work

### GAP-GF-01 (P0)
- **Question:** Full content of the Goodfire post incl. appendix, every figure, every dataset and setting.
- **Why it matters:** Reproduction target.
- **Known now:** Full post read (27,151 chars extracted incl. appendix/footnotes); 9 figure cards in probes/results/GF.md.
- **How to close:** Read fully; extract each experiment into a reproduction card.
- **Done when:** One card per figure.
- **Status:** closed — Full post read (298,235 B HTML, 27,151 chars incl appendix/footnotes) [S]; 9 reproduction cards + 1 unnumbered experiment: 13,233 tokens/400 FineWeb docs; 3,538,944 writers x 104 readers = 368,050,176 pairs -> 3,490 at |cos|>=0.30; d2027 +32.4 (~46% norm); lens 1,250 eval / 23,750 train docs. See probes/results/GF.md.

### GAP-GF-02 (P0)
- **Question:** Did Goodfire release code, data, SAEs or lens weights?
- **Why it matters:** Saves work and enables exact comparison.
- **Known now:** Unknown.
- **How to close:** Check Goodfire GitHub/HF orgs and the post links.
- **Done when:** Yes/no with links.
- **Status:** closed — No official Goodfire release of code/data/SAEs/lens weights for Inkling as of 2026-12-21 (goodfire-ai GitHub 36 repos, HF Goodfire 8 models/4 datasets, post links none) [S]. Community artifacts listed. See probes/results/GF.md.

### GAP-GF-03 (P1)
- **Question:** Which model (instruct vs base), which prompts, how many tokens, which truncation?
- **Why it matters:** Needed for a faithful reproduction.
- **Known now:** Plan says data truncation method unknown (D9).
- **How to close:** From post; else contact is user's call.
- **Done when:** Settings card.
- **Status:** partial — Post predates Base (Nov 20 vs Base Dec 11) -> likely studied Inkling-2-Mini instruct; prompts/data FineWeb 400 docs/13,233 tokens; lens 1,250/23,750 docs; truncation/BOS/readout positions not stated (D9 assumption). See probes/results/GF.md.

## G. Verification tooling

### GAP-VER-01 (P1)
- **Question:** Can Anneal be installed and produce a receipt on this Mac (or needs x86_64 Linux VM)?
- **Why it matters:** Decides Anneal scope.
- **Known now:** Alpha; plan says receipts from x86_64-linux VM [agent claim, unverified].
- **How to close:** Install, verify the README example, then one ix-kv function.
- **Done when:** Receipt or documented failure.
- **Status:** closed — Documented failure [M]: cargo-anneal 0.2.0-alpha.19 installs on arm64 macOS but verify fails missing anneal-rustc-capture; setup requires x86-64 Linux glibc (only release asset linux-x86_64, issue #988 open) -> needs x86_64 Linux VM/container. See probes/results/VER.md.

### GAP-VER-02 (P1)
- **Question:** Which Rust subset does Anneal accept in practice (structs, slices, loops, indexing)?
- **Why it matters:** Whether host code must be shaped for it.
- **Known now:** Agent cites docs/alpha.md:210 "Profile v1 refuses fields, indexing, dereferencing" [unverified by me].
- **How to close:** Read docs; try examples.
- **Done when:** Supported-feature table.
- **Status:** closed — Profile v1 scalar-only (no structs/fields/indexing/slices/refs/arrays; Goto/SwitchInt scalar control flow); Profile v2 adds owned structs, fields, arrays/slices, indexing, refs/raw pointers, Option/Result/Vec/Box with limits [S docs/alpha.md:199-290]. See probes/results/VER.md.

### GAP-VER-03 (P1)
- **Question:** Do FloatLib, TorchLean, TensorLean, VeriTile exist as described, build on Lean v4.37.0, and what do they really prove?
- **Why it matters:** Proof plan reuses them.
- **Known now:** Search-summary only.
- **How to close:** Clone, build, read main theorems.
- **Done when:** Per-library report: builds?, key theorems, license.
- **Status:** partial — All four repos exist: FloatLib MIT/v4.37.0 (build reached 8465/9150 modules in ~7 min, interrupted), TorchLean MIT/v4.37.0 (not built, same Mathlib rev), TensorLean Apache-2.0/v4.34.1, VeriTile MIT/v4.29.0. Key theorems/licence details in probes/results/VER.md.

### GAP-VER-04 (P1)
- **Question:** Lean + Mathlib build time and disk on this Mac.
- **Why it matters:** Swarm parallelism of proof packets.
- **Known now:** Unknown.
- **How to close:** Install elan; build pinned Mathlib.
- **Done when:** Times [M].
- **Status:** partial — Measured [M]: Lean 4.37.0 toolchain 1m41s / 3.3 GiB; lake exe cache get 1m58s, 9,211 files, .lake/packages 7.6 GiB (Mathlib 7.2 GiB); FloatLib build >7 min interrupted (build dir 2.4 GiB); Mathlib from source not attempted. See probes/results/VER.md.

### GAP-VER-05 (P2)
- **Question:** Real difficulty of each spec/04 theorem.
- **Why it matters:** Prioritising proof packets.
- **Known now:** Estimated only.
- **How to close:** Attempt S1, A1 statement + proof sketch first.
- **Done when:** Difficulty grade per theorem from an attempt.
- **Status:** open — not attempted yet (needs S1/A1 statement + proof sketch).

### GAP-VER-06 (P2)
- **Question:** Alternatives for host proofs if Anneal fails: Verus, Kani, Aeneas/Charon→Lean, Creusot — maturity on macOS arm64.
- **Why it matters:** Fallback path.
- **Known now:** Agent comparison only.
- **How to close:** Install each minimally; run one example.
- **Done when:** Comparison table [M].
- **Status:** partial — Verus arm64-macOS verified example in 1.75 s [M]; Kani 0.68.0 verified harness (needed pinned nightly DYLD_LIBRARY_PATH); Charon+Aeneas generated Add.lean in 1.0 s; Creusot docs/licence only (no prebuilt binaries, needs opam/Why3). See probes/results/VER.md.

## H. Speculative decoding

### GAP-SPD-01 (P1)
- **Question:** Acceptance rate of n-gram / suffix drafting on Base for code, prose, long-doc continuation.
- **Why it matters:** Whether spec decode is worth building first.
- **Known now:** Unknown.
- **How to close:** Simulate offline on the CPU reference or a baseline port.
- **Done when:** α per workload [M].
- **Status:** open — not measured (needs CPU reference/baseline port).

### GAP-SPD-02 (P2)
- **Question:** Acceptance of the instruct DSpark head on Base hidden states.
- **Why it matters:** Free drafter if it works.
- **Known now:** DSpark head ships with instruct only [M config]; window convention question open.
- **How to close:** Load head; run on Base features.
- **Done when:** α [M].
- **Status:** open — not measured.

### GAP-SPD-03 (P2)
- **Question:** Acceptance of a 2-pass self-draft (Base trained for 3).
- **Why it matters:** Zero-weight drafter on the same model.
- **Known now:** Unknown; varloop twin got gsm8k 84.0% at 1 pass vs 88.5% at 3 [S mdx] (different checkpoint).
- **How to close:** Run 2-pass vs 3-pass top-1 agreement.
- **Done when:** α [M].
- **Status:** open — not measured.

### GAP-SPD-04 (P1)
- **Question:** Real cost of verifying k tokens on MoE (expert union size).
- **Why it matters:** The speedup formula depends on it.
- **Known now:** Formula only.
- **How to close:** Measure expert union statistics from routing captures.
- **Done when:** E[|union|] per k [M].
- **Status:** open — not measured; note SRC-02 papers question union-vs-per-slot MoE bandwidth assumption.

## I. Private Apple APIs

### GAP-PRV-01 (P1)
- **Question:** Inventory of classes/symbols in AppleNeuralEngine, ANECompiler, Espresso, AGXGPURawCounter, IOGPU, IOReport.
- **Why it matters:** Starting point for every private experiment.
- **Known now:** Only the folder listing [M].
- **How to close:** Read-only class-dump / nm on the dyld shared cache extract.
- **Done when:** Inventory files.
- **Status:** closed — Read-only inventory from dyld shared cache [M]: AppleNeuralEngine 34 classes/133 exports; ANECompiler 0 classes/137 C exports (_ANECCompile*, layer descs, mutable weights); Espresso 128 classes/6574 exports incl 292 e5rt_*; AGXGPURawCounter 5 C++ exports; IOGPU 47/375; IOReport 62 exports; plus GPURawCounter, GPUInfo, ANEServices, ANEClientSignals, MilAneflow. See probes/results/PRV-01.md and probes/results/private/.

### GAP-PRV-02 (P1)
- **Question:** Which IOReport channels exist on M4 Max / macOS 26.5.2 (GPU/CPU/ANE/DRAM energy, bandwidth) and which work without sudo?
- **Why it matters:** Joules/token and bandwidth monitoring.
- **Known now:** Tools (macmon, mactop, macpow) use it; some channels broke on newer macOS [search-summary].
- **How to close:** Enumerate channels; sample during a GPU load.
- **Done when:** Channel list with units and sudo needs [M].
- **Status:** closed — IOReport [M]: 10,674 channels / 143 groups; 142/143 groups sample without sudo (only AMC Stats needs privilege). Energy Model (328 channels) works without sudo: CPU/GPU/ANE/DRAM energy in mJ (GPU also nJ); under ~1.6 s ANE load ANE 4171 mJ, CPU 2282 mJ, GPU 156 mJ, DRAM 1408 mJ. Bandwidth group is PCIe-only; DRAM/ANE bandwidth lives in privileged AMC Stats. See probes/results/PRV-02.md.

### GAP-PRV-03 (P2)
- **Question:** AGXGPURawCounter / Metal counter sets: what per-kernel counters are readable?
- **Why it matters:** Occupancy, stall reasons, cache hit rates for tuning.
- **Known now:** Unknown.
- **How to close:** Public MTLCounterSet first; then private framework inventory.
- **Done when:** Counter list [M].
- **Status:** closed — Public Metal on M4 exposes only timestamp/GPUTimestamp; supportsCounterSampling(.atStageBoundary) true; sample buffer creation succeeds. Private AGXGPURawCounter has 5 C++ exports + 3905 hashed DeviceCounters; GRCCopyAllCounterSourceGroup returns 0 groups unprivileged (Fail to instantiate). See probes/results/PRV-03.md.

## J. Performance

### GAP-PERF-01 (P0)
- **Question:** Measured tok/s and TTFT of llama.cpp and MLX for Inkling-2-Mini(-Base) on this Mac over the length grid.
- **Why it matters:** The bar to beat; sanity check for our byte model.
- **Known now:** Not measured; community claims unverified.
- **How to close:** T-BENCH B2 packets.
- **Done when:** Grid report [M].
- **Status:** partial — Availability/blockers/commands documented [M+S]: llama.cpp GGUF exists for instruct (~17.6 GB NVFP4), Base requires conversion; MLX PR unmerged; transformers CPU reference exists; no Base weights downloaded/benchmarked -> tok/s/TTFT grid still open. See probes/results/PERF-01.md.

### GAP-PERF-02 (P1)
- **Question:** Sustained vs burst performance on battery and AC, display on/off.
- **Why it matters:** Laptop reality.
- **Known now:** Unknown.
- **How to close:** P-THERM.
- **Done when:** Curves [M].
- **Status:** partial — Recon [M]: AC attached, battery 80% not charging, display asleep, sleep prevented. Clean AC sustained GPU MMA 30 s: 15.56 TFLOPS stable (no throttling). Battery/unplugged and display-on 10-min runs not run. See probes/results/CO.md and PERF-02.md.

### GAP-PERF-03 (P0)
- **Question:** Is the byte model right? Dense bf16 2.72 GB + experts 1.84 GB + unembed 0.92 GB per token.
- **Why it matters:** Every speed estimate.
- **Known now:** From tensor headers by an agent [M-derived], not re-derived by me.
- **How to close:** Recompute from the safetensors header in ix-weights.
- **Done when:** Byte table regenerated [M].
- **Status:** closed — Recomputed from safetensors header [M]: dense 2,730,577,920 B (2.7306 GB; spec 2.72 low by 0.39%), experts 1,839,368,982 B (1.8394 GB; 1,576,602,390 NVFP4 + 262,766,592 MXFP8), unembed full 926,318,592 B (0.9263 GB; real-vocab 921,867,264 B), total core 5,496,265,494 B (5.4963 GB / 5.119 GiB). spec/01 updated. See probes/results/PERF-03.md.

## K. Data, evals, licences

### GAP-DAT-01 (P0)
- **Question:** Which fixed corpus and prompt set for accuracy (perplexity, KL, top-1) on a Base model?
- **Why it matters:** Accuracy claims need a pinned dataset.
- **Known now:** Plan mentions FineWeb; not chosen.
- **How to close:** Pick, pin by hash, licence check.
- **Done when:** Dataset card.
- **Status:** closed — Pinned dataset card [S]: FineWeb sample/10BT shard 000_00000.parquet sha256 6b552ea4... at rev 9bb295dd... (ODC-By 1.0), optional second shard; WikiText-103-raw validation sha256 204929b7... (CC-BY-SA-3.0/GFDL); deterministic 400-doc / 1M-token protocol. Local bytes not downloaded/re-hashed. See probes/results/DAT.md.

### GAP-DAT-02 (P1)
- **Question:** Capability evals suitable for a Base model (few-shot) to gate FAST modes.
- **Why it matters:** KL alone can hide capability loss.
- **Known now:** Not chosen.
- **How to close:** Select few-shot suites; run on baseline.
- **Done when:** Eval list + baseline numbers [M].
- **Status:** partial — Eval selection/licences/harness verified [S]: HellaSwag, ARC-Easy, ARC-Challenge, PIQA (licence unknown), LAMBADA-OpenAI, GSM8K 5-shot, held-out FineWeb-Edu PPL, code PPL; optional WinoGrande, OpenBookQA, CommonsenseQA, MMLU; paired C-vs-FAST <=1pt gate. Baseline numbers pending. See probes/results/DAT-02.md.

### GAP-DAT-03 (P2)
- **Question:** Licences: model (Apache-2.0 [S]), SGLang vendored code (Apache-2.0), any Lean libraries, datasets.
- **Why it matters:** Repo hygiene.
- **Known now:** Partly known.
- **How to close:** Check each.
- **Done when:** Licence table.
- **Status:** closed — Licence table [S]: model Apache-2.0, vendored SGLang Apache-2.0, FloatLib/TorchLean MIT, TensorLean Apache-2.0, VeriTile MIT, Anneal BSD-2/Apache-2/MIT, mbx/Verus MIT, Kani/Aeneas/Charon Apache-2.0, Creusot LGPL-2.1, objc2-metal Zlib/Apache-2/MIT, lm-eval MIT; datasets table; flagged PIQA unknown, HellaSwag upstream blocked, repo has no root LICENSE. See probes/results/DAT.md.

## L. Secondary sources

### GAP-SRC-01 (P3)
- **Question:** Inkling 2 Mini benchmark numbers (Artificial Analysis, MindStudio, llm-stats) conflict.
- **Why it matters:** Only context, not decisions.
- **Known now:** Aggregator numbers [search-summary].
- **How to close:** Read model card tables directly.
- **Done when:** Cited table.
- **Status:** closed — Canonical version-keyed table fetched from model card/AA/MindStudio/llm-stats [S]; conflicts are version/time/definition drift (AA index 20.1/20 vs 19; 5.4B active/token vs 3.4B single-pass; context 1M vs 262k; speed 98/102/280 tok/s; cost/time; cached input). See probes/results/SRC-01.md.

### GAP-SRC-02 (P2)
- **Question:** FlashAttention-4, FP4 attention, looped-KV papers, spec-decode studies: read only via summaries.
- **Why it matters:** Kernel and KV design ideas.
- **Known now:** Search-summary.
- **How to close:** Read each primary paper relevant to a packet before that packet starts.
- **Done when:** Notes per paper linked from the packet.
- **Status:** partial — Notes per primary paper with links [S]: FA4 arXiv 2603.05451; FP4 attention 2609.04105/2603.00040/2609.33135/2505.11594/2611.03344; looped-KV 2607.15456/2610.02383/2510.24824/2611.04137/2611.39694/2610.07940/2605.07721/2610.33360; spec decode 2211.17192/2302.01318/2411.04975/2601.11580/2607.17283/2610.34440/2610.38981/2602.06036 + Lossless Illusion. Deeper per-packet reads remain. See probes/results/SRC-02.md.

## M. My own review

### GAP-REV-01 (P1)
- **Question:** The 98K-character agent plan (docs/research/PLAN_FINAL.md) not fully read by me.
- **Why it matters:** Claims in it may be wrong.
- **Known now:** Structure + key sections read.
- **How to close:** Full read; move verified claims into spec/, mark the rest.
- **Done when:** Every spec/ claim traceable to a verified source.
- **Status:** partial — Full read (1,077 lines / 99,470 B) + traceability audit done [M+S]; 12 concrete spec corrections listed (refsrc/inkling2.py corrupted concat; refmath errata not folded; cross-refs; spec/04 over-claims; spec/01 F32 queries; spec/06 Goodfire variant; PLAN_FINAL F32 size/GF settings). Corrections not all applied; see probes/results/REV-01.md.

## N. Build infrastructure

### GAP-INF-01 (P1)
- **Question:** Does mbx (mr-boxington) work with this workspace layout and many worktrees on macOS?
- **Why it matters:** Swarm build speed.
- **Known now:** README read only.
- **How to close:** Install; build a 3-crate skeleton in 3 worktrees.
- **Done when:** Cache hit report [M].
- **Status:** closed — mbx 2.5.1 arm64 release works [M]: 3-crate workspace across 3 worktrees -> 4/4 cache hits in worktrees 2 and 3, 0 misses; APFS cloning supported; doctor showed 45 GiB default budget + temp-volume atime warning. Not on PATH yet. See probes/results/INF.md.

### GAP-INF-02 (P1)
- **Question:** Disk budget: weights 19.5 GB + repack + captures + Lean/Mathlib + per-worktree targets vs 325 GB free.
- **Why it matters:** Avoid filling the SSD mid-run.
- **Known now:** 325 GB free [M].
- **How to close:** Estimate per component; set quotas.
- **Done when:** Budget table.
- **Status:** closed — Budget table [M+S+E]: free disk 322 GiB at start / 300 GiB after 16 GiB scratch; Lean toolchain 3.3 GiB + Mathlib packages 7.6 GiB + FloatLib build 2.4 GiB; steady-state model/packs/captures/FineWeb ~72 GB; activation buffers 50-150 GB largest risk; recommended quotas in probes/results/INF.md.

### GAP-INF-03 (P1)
- **Question:** How many agents can run at once on this Mac without starving GPU/memory leases?
- **Why it matters:** Swarm size.
- **Known now:** Workflow cap is 14 agents; machine limits unknown.
- **How to close:** Trial with 4, 8, 14 builders on wave-1 packets.
- **Done when:** Recommended swarm size [M].
- **Status:** open — not measured (swarm size trial pending).

## O. Community sources: issues, PRs, discussions (NOT read)

I had not looked at any GitHub issue, PR or Hugging Face discussion before this section. Titles are now indexed in
[docs/research/community-index.md](../docs/research/community-index.md); none are read. Search hit result limits in llama.cpp, vLLM and SGLang, so even the index is incomplete.

### GAP-COM-01 (P0)
- **Question:** What do the open bugs in other engines say about traps in this exact model?
- **Why it matters:** Each is a free warning for our own design. Titles alone already show real traps:
  - llama.cpp #32798: tokenizer ids differ from HF because `ignore_merges` is off (hits GAP-MOD-04).
  - llama.cpp #32778: prompts over ~96 tokens give all-'?' output; #32710 perplexity NaN on CUDA.
  - llama.cpp #33091 / vLLM #75376: draft head vocab padded 201024 vs 200058 breaks loaders.
  - vLLM #70267: DSpark greedy output differs from no speculation, deterministically (so "lossless" spec decode is broken in practice there).
  - vLLM #70043/#70473 (via #74329): same-step prefix-hit hazard on short-conv models (hits F-PREFIX design).
  - vLLM #69715, #69280: conv-state and hybrid KV reservations 2–4× off (hits ix-kv sizing).
  - vLLM #74431: int32 pointer-offset overflow in the qkvr prep kernel (long context).
  - SGLang #51102: sigmoid top-k renorm gives NaN when all selected scores underflow (cspec edge case).
  - SGLang #46572: padding rows written into KV slot 0 → NaN logits.
  - SGLang #48150, #59142: MoE and TP reductions not deterministic (hits our determinism contract assumptions).
  - transformers #51205: short conv ignores sequence boundaries in packed batches.
  - llama.cpp #32846: 21% of prefill in the depth-mix (attention-residual) chain.
- **Known now:** titles only [unverified].
- **How to close:** read every Inkling-tagged issue and PR in llama.cpp, vLLM, SGLang, transformers, mlx-lm; extract each root cause into a "trap card" mapped to our module and test.
- **Done when:** trap list in docs/research/traps.md, each with link, root cause, affected ix module, regression test id.
- **Status:** open

### GAP-COM-02 (P0)
- **Question:** Does Hugging Face transformers already ship an Inkling2Loop implementation (issues #51205, #51352, #51464 suggest yes), and does it load Base on CPU or MPS?
- **Why it matters:** A third independent reference implementation (GAP-MOD-08); MPS segfault reported (#51464).
- **Known now:** issue titles only.
- **How to close:** read transformers source + those issues; try a CPU load.
- **Done when:** yes/no + version + load result [M].
- **Status:** partial — transformers 5.27.1 ships built-in `inkling2_loop`; synthetic tiny CPU forward succeeded (3.08M params, finite logits) [M]; full Base load not run. See probes/results/MOD-07-08.md.

### GAP-COM-03 (P0)
- **Question:** What have others already achieved on Macs?
- **Why it matters:** Our speed bar and ideas. Titles: HF Inkling-2-Mini #98 "Native Swift 6 & Apple Core AI ports for Mac (68.8 tok/s, untouched NVFP4/MXFP8)", #100 "MacInfer ... 24 GB Macs", unsloth GGUF #28 "M5 Max notes", unsloth #47 MacBook Air M4.
- **Known now:** titles only; my own estimate for exact bf16 was ~74 tok/s [E], so 68.8 tok/s [unverified] means the bar is already near our ceiling.
- **How to close:** read each; reproduce the best one on this Mac.
- **Done when:** measured tok/s of each reproducible port [M] + their techniques listed.
- **Status:** open

### GAP-COM-04 (P0)
- **Question:** What has the community found about the loop itself?
- **Why it matters:** Directly about Base and our search space. Titles: HF Base #3 "28-arm study on Base & varloop: sparse pass KV masking, 1.53× adaptive looping, controller-frozen post-training"; HF Inkling-2-Mini #108 "fixed loop gates (no training, +12.5% decode)"; #99 "memory-hierarchy spread ... six hidden architecture traps"; #93 "4.27× prefill speedup"; llama.cpp #32768 cross-pass KV sharing, #34081 generic loop mechanism, #32785 / #32718 per-pass KV placement.
- **Known now:** titles only.
- **How to close:** read all; classify each claim by our ladder level (exact vs lossy) and verify the exact ones.
- **Done when:** claims table with ladder level and our verification status.
- **Status:** open

### GAP-COM-05 (P1)
- **Question:** Anneal's open defects that affect us.
- **Why it matters:** #988 aarch64-darwin build fails (macOS realpath), #1120 inline spec lowering rejects Option/generics/tuples, #987 Profile v1 stepper faults on compiler asserts, #986 deserialisation failures.
- **Known now:** titles only.
- **How to close:** read; reproduce on this Mac during GAP-VER-01.
- **Done when:** list of blockers for our use.
- **Status:** partial — #988 confirmed: anneal-rustc-capture missing on arm64 macOS; setup requires x86-64 Linux glibc; only linux-x86_64 release asset [M]. Other defects (#1120/#987/#986) not reproduced. See probes/results/VER.md.

### GAP-COM-06 (P1)
- **Question:** Other sources never checked at all: Thinking Machines blog / tech report / model card in full, Tinker docs and cookbook, HF Spaces using the model (e.g. Synkling-2-Mini-Report, Post-Training-Inkling-on-Cyber-Data), arXiv papers on Inkling, Reddit / Hacker News / X threads, Goodfire GitHub/HF orgs, mlx-lm PR #2086 discussion, unsloth #20 "1.9× faster inference".
- **Why it matters:** Primary architecture details and prior results may be there.
- **Known now:** nothing.
- **How to close:** one reading packet per source family.
- **Done when:** each source family has a notes file with links.
- **Status:** open
