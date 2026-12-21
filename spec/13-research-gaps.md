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

| Status (backfill 2026-12-21 + NPU/co-execution probe passes) | Count |
|---|---|
| closed | 13 |
| partial | 47 |
| open | 11 |
| New gaps (section P, all open) | 57 (P0 10, P1 27, P2 15, P3 5) |

See docs/research/BACKFILL.md for coverage and docs/research/traps.md for trap cards. Findings use the tags above; "claimed, not confirmed" marks reader claims a verifier rejected or could not check.

## Index

| Id | Priority | Status | Question (short) |
|---|---|---|---|
| GAP-ANE-01 | P0 | partial | What is the ANE peak throughput on this M4 Max for fp16 matmul and int8 matmul, at the s… |
| GAP-ANE-02 | P0 | partial | What dispatch latency does one ANE call have (submit → complete), and how does it scale … |
| GAP-ANE-03 | P0 | partial | Which ops and dtypes does the ANE support natively (matmul, gather, softmax, RMSNorm, ta… |
| GAP-ANE-04 | P1 | partial | What are the ANE limits: max tensor dims, on-chip SRAM size, weight size per compiled pr… |
| GAP-ANE-05 | P1 | partial | Can ANE inputs/outputs alias GPU buffers (IOSurface) with no copy, and what is the cross… |
| GAP-ANE-06 | P1 | closed | What exact numerics does the ANE use (fp16 accumulate? fp32 accumulate? rounding mode)? |
| GAP-ANE-07 | P1 | closed | What does the private path (_ANEClient, _ANECompiler, Espresso e5rt) give beyond public … |
| GAP-ANE-08 | P2 | closed | How long does ANE compilation take for a layer-sized graph, and can compiled programs be… |
| GAP-SME-01 | P1 | partial | What is SME2 peak throughput on this M4 Max for fp32, bf16→fp32, fp16→fp32 and int8→int3… |
| GAP-SME-02 | P2 | partial | How many SME units exist (one per cluster?) and what does streaming-mode entry/exit cost? |
| GAP-SME-03 | P2 | open | Can SME2 reproduce cspec rounding exactly (fp32 accumulation order, bf16 RNE)? |
| GAP-CPU-04 | P1 | open | How fast is the plain-CPU fp64 and C-mode reference (layer-streamed) on 12 P-cores? |
| GAP-GPU-01 | P0 | partial | Real sustained DRAM bandwidth for read, write, copy across buffer sizes 64 KB to 16 GB. |
| GAP-GPU-02 | P1 | open | Size and behaviour of the system-level cache (SLC) on M4 Max. |
| GAP-GPU-03 | P0 | partial | Is bf16 simdgroup-matrix math native on M4 or emulated, and what are fp16 vs bf16 peaks? |
| GAP-GPU-04 | P1 | partial | What does the Metal 4 tensor API / Metal Performance Primitives accelerate on M4 (no M5 … |
| GAP-GPU-05 | P0 | partial | Barrier, dispatch and command-buffer commit→complete latency. |
| GAP-GPU-06 | P0 | partial | macOS GPU watchdog: longest command buffer before the system kills it, with display on a… |
| GAP-GPU-07 | P0 | partial | Float behaviour of Metal on M4: denormal flush, fma contraction, fast-math defaults, pre… |
| GAP-GPU-08 | P0 | partial | Are simdgroup-matrix results deterministic and row-independent (output row r depends onl… |
| GAP-GPU-09 | P1 | partial | Threadgroup memory size, max threads, occupancy rules on M4 Max. |
| GAP-GPU-10 | P3 | partial | What machine code does the Metal compiler emit for our kernels (G16 ISA)? |
| GAP-GPU-11 | P0 | closed | objc2-metal (Rust bindings) coverage of Metal 4: MTL4CommandQueue, argument tables, resi… |
| GAP-GPU-12 | P0 | partial | GPU-wired memory cap at default iogpu.wired_limit_mb=0: exact bytes. |
| GAP-CO-01 | P0 | partial | How much does each unit (GPU, CPU-SME2, ANE) slow the others when running at the same ti… |
| GAP-CO-02 | P1 | partial | Cross-unit sync latency (GPU→CPU event, CPU→GPU, ANE↔GPU). |
| GAP-CO-03 | P1 | partial | Power/thermal limits when all units run: does the GPU clock drop when CPU or ANE load ri… |
| GAP-MOD-01 | P0 | partial | Is refmath.md exactly right? Every equation checked against SGLang source line by line. |
| GAP-MOD-02 | P0 | partial | NVFP4 nibble order, E4M3 scale layout, per-tensor amax and outer_scale_denominator seman… |
| GAP-MOD-03 | P0 | partial | MXFP8 (layers 20–23) scale layout and dtype. |
| GAP-MOD-04 | P0 | partial | BOS handling, tokenizer edge cases (tiktoken vs tokenizer.json), special tokens in Base. |
| GAP-MOD-05 | P0 | partial | Short-conv dtype, state layout and index convention (static_w row order; weight_proj inp… |
| GAP-MOD-06 | P0 | closed | Attention residual details: block boundaries, normalize-values, output_query, cross-pass… |
| GAP-MOD-07 | P0 | partial | Do llama.cpp (ggml-org GGUF) and MLX (mlx-lm PR #2086) load the BASE checkpoint and run … |
| GAP-MOD-08 | P1 | closed | Does an official reference (HF transformers modeling code for inkling2_loop) exist and r… |
| GAP-MOD-09 | P1 | partial | Numerics of the official SGLang path (W4A4 activation quantisation per backend, reductio… |
| GAP-MOD-10 | P3 | open | Vision tower behaviour on Base. |
| GAP-GF-01 | P0 | closed | Full content of the Goodfire post incl. appendix, every figure, every dataset and setting. |
| GAP-GF-02 | P0 | closed | Did Goodfire release code, data, SAEs or lens weights? |
| GAP-GF-03 | P1 | partial | Which model (instruct vs base), which prompts, how many tokens, which truncation? |
| GAP-VER-01 | P1 | partial | Can Anneal be installed and produce a receipt on this Mac (or needs x86_64 Linux VM)? |
| GAP-VER-02 | P1 | closed | Which Rust subset does Anneal accept in practice (structs, slices, loops, indexing)? |
| GAP-VER-03 | P1 | partial | Do FloatLib, TorchLean, TensorLean, VeriTile exist as described, build on Lean v4.37.0, … |
| GAP-VER-04 | P1 | open | Lean + Mathlib build time and disk on this Mac. |
| GAP-VER-05 | P2 | open | Real difficulty of each spec/04 theorem. |
| GAP-VER-06 | P2 | partial | Alternatives for host proofs if Anneal fails: Verus, Kani, Aeneas/Charon→Lean, Creusot —… |
| GAP-SPD-01 | P1 | partial | Acceptance rate of n-gram / suffix drafting on Base for code, prose, long-doc continuati… |
| GAP-SPD-02 | P2 | partial | Acceptance of the instruct DSpark head on Base hidden states. |
| GAP-SPD-03 | P2 | partial | Acceptance of a 2-pass self-draft (Base trained for 3). |
| GAP-SPD-04 | P1 | partial | Real cost of verifying k tokens on MoE (expert union size). |
| GAP-PRV-01 | P1 | closed | Inventory of classes/symbols in AppleNeuralEngine, ANECompiler, Espresso, AGXGPURawCount… |
| GAP-PRV-02 | P1 | partial | Which IOReport channels exist on M4 Max / macOS 26.5.2 (GPU/CPU/ANE/DRAM energy, bandwid… |
| GAP-PRV-03 | P2 | partial | AGXGPURawCounter / Metal counter sets: what per-kernel counters are readable? |
| GAP-PERF-01 | P0 | partial | Measured tok/s and TTFT of llama.cpp and MLX for Inkling-2-Mini(-Base) on this Mac over … |
| GAP-PERF-02 | P1 | partial | Sustained vs burst performance on battery and AC, display on/off. |
| GAP-PERF-03 | P0 | partial | Is the byte model right? Dense bf16 2.72 GB + experts 1.84 GB + unembed 0.92 GB per token. |
| GAP-DAT-01 | P0 | partial | Which fixed corpus and prompt set for accuracy (perplexity, KL, top-1) on a Base model? |
| GAP-DAT-02 | P1 | open | Capability evals suitable for a Base model (few-shot) to gate FAST modes. |
| GAP-DAT-03 | P2 | partial | Licences: model (Apache-2.0 [S]), SGLang vendored code (Apache-2.0), any Lean libraries,… |
| GAP-SRC-01 | P3 | closed | Inkling 2 Mini benchmark numbers (Artificial Analysis, MindStudio, llm-stats) conflict. |
| GAP-SRC-02 | P2 | partial | FlashAttention-4, FP4 attention, looped-KV papers, spec-decode studies: read only via su… |
| GAP-REV-01 | P1 | open | The 98K-character agent plan (docs/research/PLAN_FINAL.md) not fully read by me. |
| GAP-INF-01 | P1 | open | Does mbx (mr-boxington) work with this workspace layout and many worktrees on macOS? |
| GAP-INF-02 | P1 | open | Disk budget: weights 19.5 GB + repack + captures + Lean/Mathlib + per-worktree targets v… |
| GAP-INF-03 | P1 | open | How many agents can run at once on this Mac without starving GPU/memory leases? |
| GAP-COM-01 | P0 | closed | Traps found by other engines' bug trackers |
| GAP-COM-02 | P0 | partial | Does transformers ship Inkling2Loop; does it load Base |
| GAP-COM-03 | P0 | partial | What others achieved on Macs already |
| GAP-COM-04 | P0 | partial | Community findings on the loop |
| GAP-COM-05 | P1 | closed | Anneal defects affecting us |
| GAP-COM-06 | P1 | partial | Source families never checked |
| GAP-NEW-01 | P0 | open | How fast and how correct is llama.cpp on Base on this M4 Max: mainline vs Unsloth fork b… |
| GAP-NEW-02 | P0 | open | Is B=1 decode on M4 Max launch/latency-bound rather than bandwidth-bound? |
| GAP-NEW-03 | P0 | open | Are all our Metal kernels (GEMV/GEMM, attention split, attn_res, conv, router) bitwise r… |
| GAP-NEW-04 | P0 | open | Which expert numerics is "the model" for the C-mode ladder: W4A4/W8A8 activation fake-qu… |
| GAP-NEW-05 | P0 | open | What exactly is scale_selection_rule fouroversix_mae, and is SGLang/vLLM's implementatio… |
| GAP-NEW-06 | P0 | open | Do Metal serial compute encoders on M4 Max need memory barriers between dependent dispat… |
| GAP-NEW-07 | P0 | open | Is fp32 add/mul/fma on the M4 GPU round-to-nearest-even (MSL also allows RTZ), and the s… |
| GAP-NEW-08 | P0 | open | Can a 19.5 GB newBufferWithBytesNoCopy over the mmapped safetensors be created (maxBuffe… |
| GAP-NEW-09 | P0 | open | Does our decoder's reading of the safetensors NVFP4 bytes match an independent decode bi… |
| GAP-NEW-10 | P0 | open | What is the ANE weight-read (DRAM) bandwidth on M4 Max (base M4 ~67 GB/s)? |
| GAP-NEW-11 | P1 | open | What error band does each external engine (MLX PR #2086, llama.cpp native-NVFP4 GGUF, HF… |
| GAP-NEW-12 | P1 | open | Exact per-element formula and op order of the SiTU expert activation (llama.cpp "situ", … |
| GAP-NEW-13 | P1 | open | Relative-position bias index: bins for empty/future cells, positions ≥ 2^24, and is the … |
| GAP-NEW-14 | P1 | open | Are NVFP4 per-expert outer scales (amax/2688, ~4e-5..2e-4) and MXFP8 E8M0 exponents with… |
| GAP-NEW-15 | P1 | open | Can TxVerify (mlc-ai/tx-verify), AIRLean, or VerifiedGPU graded-effect typing be adapted… |
| GAP-NEW-16 | P1 | open | Exact conv-state row layout per visit (4 streams; K/V per KV head, attn/mlp full width) … |
| GAP-NEW-17 | P2 | open | Enumerate vLLM Inkling PRs beyond the 300-hit search cap. |
| GAP-NEW-18 | P1 | open | Does SGLang main use a stable log-domain router normalization in every Inkling-2 path? |
| GAP-NEW-19 | P1 | open | What are the 8600 output columns of the fused kvqr projection, and is [T,8600] ever mate… |
| GAP-NEW-20 | P2 | open | Where do padding/stale rows first become non-finite under graph replay; can a real-token… |
| GAP-NEW-21 | P2 | open | SGLang noise floor with --enable-deterministic-inference (same build twice, teacher-forc… |
| GAP-NEW-22 | P3 | open | Exact NVFP4/MXFP8 expert byte count and BF16-expanded size (45.6 GiB in #53269 vs 49 GiB… |
| GAP-NEW-23 | P1 | open | Does transformers ≥5.24 (5.27.1) load Base on this 64 GB Mac on CPU (bf16 or fp32), and … |
| GAP-NEW-24 | P1 | open | How does the metal-moe-decode hub kernel (draft PR #51062) do NVFP4/MXFP8 gathered matve… |
| GAP-NEW-25 | P2 | open | Do HF bf16 lm_head logits and bf16 attention probabilities flip greedy tokens or change … |
| GAP-NEW-26 | P1 | open | Does Metal 4 matmul2d on M4 Max give real speedup for the MXFP8 tail and bf16 prefill at… |
| GAP-NEW-27 | P2 | open | What causes llama.cpp's ~146 KB/token wired KV on Inkling (unbounded SWA visits? 4-slot … |
| GAP-NEW-28 | P3 | open | Do MLX Metal qmm/gather_qmm kernels round the NVFP4 global factor to bf16 like (claimed)… |
| GAP-NEW-29 | P1 | open | Plain autoregressive tok/s of the fastest exact/near-exact Metal engines (alexpospekhov … |
| GAP-NEW-30 | P1 | open | Was the training-time KV cache MXFP8 (Reddit claim), so that bf16 KV is not the training… |
| GAP-NEW-31 | P1 | open | What is Base's maximum supported context (text_config has no max_position_embeddings; ca… |
| GAP-NEW-32 | P2 | open | Does Base show cos_drift(p2→p3) ≈ 0.76 (Base #3), per layer and token? |
| GAP-NEW-33 | P1 | open | Real expert-union size U(k) and cross-pass expert reuse on Base (claims 38-52 experts pe… |
| GAP-NEW-34 | P1 | open | Do third-party Base GGUFs (bartowski, AtomicChat, jan1k NVFP4, lyraaaa) keep NVFP4 exper… |
| GAP-NEW-35 | P1 | open | Does full Anneal verify work in an aarch64-linux lima VM via Nix .#omnibus-archive captu… |
| GAP-NEW-36 | P1 | open | Can our Anneal targets (block tables, rings, nibble unpack) stay in Profile v1 by passin… |
| GAP-NEW-37 | P2 | open | Do FloatLib NVFP4/MX block-dot theorems (Numerics/Quantization/Block/{Dot,Working}.lean)… |
| GAP-NEW-38 | P1 | open | Which state does each Goodfire lens read (running sum, sublayer input x', mixed final_in… |
| GAP-NEW-39 | P1 | open | Are the d2027 outlier and the B3-dominant cross-loop reading present in Base, or created… |
| GAP-NEW-40 | P2 | open | Where did varloop branch from the Base lineage, and how much do Base, Instruct and varlo… |
| GAP-NEW-41 | P2 | open | What lens designs won the NDIF Looped Lens Challenge? |
| GAP-NEW-42 | P1 | open | Is the M4 Max ANE accumulator Q15.16 with half-away rounding (751K, base M4) or fp32-cla… |
| GAP-NEW-43 | P1 | open | Can MTLSharedEvent / IOSurfaceSharedEvent sync GPU and ANE without CPU round trips? |
| GAP-NEW-44 | P1 | open | Does weight patching/reload without recompile work on macOS 26.5.2 / h16g (Orion yes on … |
| GAP-NEW-45 | P2 | open | How many dense Inkling layer visits fuse into one ANE program before compile time or the… |
| GAP-NEW-46 | P2 | open | Do self-compiled ANECCompile .hwx files load via _ANEModel without aned recompiling on t… |
| GAP-NEW-47 | P1 | open | Does unentitled _ANEClient / _ANEInMemoryModel compile+evaluate work on macOS 26.5.2? |
| GAP-NEW-48 | P2 | open | Does SME2 BFMOPA/BFDOT round IEEE-style or with non-IEEE BF16 semantics when FEAT_EBF16=0? |
| GAP-NEW-49 | P1 | open | Does B=1 decode run at the top GPU clock, or does light-load clock policy lower it? |
| GAP-NEW-50 | P1 | open | Is AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1 effective on M4 Max / macOS 26.5, and what does it c… |
| GAP-NEW-51 | P3 | open | Is moving to macOS 27 / Xcode 27 (Metal 4.1) worth it given fp8 MPP is emulated on M4 an… |
| GAP-NEW-52 | P2 | open | Does root make AMC Stats byte counters subscribable on M4 Max / 26.5.2? |
| GAP-NEW-53 | P1 | open | How accurate is the PMP AMCC histogram average vs a known-byte bandwidth kernel? |
| GAP-NEW-54 | P3 | open | Can AGXCompilerCore AIRNTEmitAssembly (or an env-var dump) produce G16 assembly? |
| GAP-NEW-55 | P2 | open | Which IOReport/CLPC energy sources stay valid if the machine updates to macOS 27? |
| GAP-NEW-56 | P2 | open | Acceptance of incoai DFlash2 and the instruct DSpark head on Base, and do their licences… |
| GAP-NEW-57 | P3 | open | Reddit r/LocalLLaMA Inkling threads (unreachable via curl). |

## A. Neural Engine (NPU)

### GAP-ANE-01 (P0)
- **Question:** What is the ANE peak throughput on this M4 Max for fp16 matmul and int8 matmul, at the shapes this model uses (2304×1152, 2304×3072, batch 1..512)?
- **Why it matters:** Decides whether the ANE can take prefill or a draft model at all (ix-device placement, spec/05 search space).
- **Known now:** Apple marketing figure for M4 ANE ≈ 38 TOPS int8 [from memory, unverified]; no measurement on M4 Max.
- **How to close:** Probe P-ANE: compile single-matmul graphs via Core ML (public) and via _ANEClient (private); time 1000 runs; sweep shapes and batch.
- **Done when:** Table of TFLOPS/TOPS per shape × dtype × API path, n ≥ 5, [M].
- **Status:** partial — fp16 Core ML matmul sweep (32 shapes) [M]: peak 9.88 TFLOPS (2304x2304x3072), 9.61 TFLOPS (2304x1152x2304); routing: CPU for M<=64 at 2304x1152, ANE preferred M>=128 or 64x2304x3072; M=2304,N=128 ANE slower than CPU (996 vs 555 us). int8 matmul not available via MIL (fp16/fp32/int32 only). See probes/results/ANE.md.
- **Correction (verified):** Known-now correction: Apple rates M4/M4 Pro/M4 Max at 38 TOPS on the same 16-core NE (no longer "from memory"); measured M4 fp16 18.6 TFLOPS, W8A8 35.1 TOPS [S https://github.com/hollance/neural-engine/blob/master/docs/supported-devices.md; https://github.com/maderix/ANE].
- **Findings:**
  - [M] this machine: ioreg H11ANE h16g, NumANECores 16, ANEVersion 208/minor 17.
  - [S] M4 (H16G) fp16 peak 18.6 TFLOPS (deep conv graph), W8A8 35.1 TOPS (1.88x) — https://github.com/maderix/ANE README.
  - [S] 16 NE × 256 fp16 MAC/cycle; h16g freq table max 2364 MHz → ~19.4 TFLOPS [E]; M4 ANE weight-read ~67 GB/s (base M4; M4 Max unknown) — https://751k.github.io/Apple-Neural-Engine-Microarchitecture-Study-M6/en/ §4.4-4.6, §7.5.
  - Claimed, not confirmed: single-matmul 5.7/4.0 TFLOPS (maderix Substack Part 2), community M4 Max inmem_peak 10.93 TFLOPS.
  - Still open: Inkling shapes (2304×1152, 2304×3072, batch 1..512) on this M4 Max [M]. Notes: docs/research/notes/ane.md

### GAP-ANE-02 (P0)
- **Question:** What dispatch latency does one ANE call have (submit → complete), and how does it scale with graph size?
- **Why it matters:** Decode is 48 visits × several ops per token; if a call costs ~ms the ANE is useless for decode, only for prefill/drafting.
- **Known now:** Unknown.
- **How to close:** Probe: empty/tiny graph round trip, both API paths, 10K samples, p50/p99.
- **Done when:** Latency distribution [M].
- **Status:** partial — Core ML prediction floor [M]: smallest ANE-preferred graph (transpose 1x128x2304) p50 119.9 us / p99 141 us (2000 runs); identity 201 us; conv 283 us; CPU-routed tiny conv floor 30 us. Includes host/I/O overhead; pure hardware submit->complete needs private _ANEClient. See probes/results/ANE.md.
- **Findings:**
  - [S] ~190 us/call M1, 0.23 ms floor, one firmware command in flight — https://arxiv.org/abs/2606.22283 §2.3-2.4.
  - [S] ~90 us/call, 70 us floor, flat 1..128 fused ops (M5 Pro e5rt) — https://arxiv.org/abs/2606.17090 §5.4; 117 vs 106 us direct (M5) — https://github.com/thebasedcapital/ane-infer docs/ane-internals.md.
  - [S] Core ML: ~30 us submit + 130-325 us completion, ~384 us idle gap between sync calls; segmenter needs 0.25-0.375 ms saving — 751K §5.2, §6.5.
  - [S] Orion contradicts itself (0.03 ms / 0.095 ms / 2.3 ms IOSurface round trip) — https://arxiv.org/abs/2603.06728.
  - Still open: p50/p99 on M4 Max per API path [M].

### GAP-ANE-03 (P0)
- **Question:** Which ops and dtypes does the ANE support natively (matmul, gather, softmax, RMSNorm, tanh, sigmoid, conv1d, top-k), and which fall back to CPU/GPU?
- **Why it matters:** Model has MoE gather, top-8 routing, softcaps, short conv, L2 clip; unsupported ops force round trips.
- **Known now:** maderix wiki reportedly says some elementwise ops fall back to CPU [search-summary].
- **How to close:** Read ANE architecture paper (arXiv 2606.22283), maderix/ANE wiki, ANEForge; then compile one graph per op and inspect the Core ML compute-unit report / private compiler output.
- **Done when:** Op × dtype support matrix with source per cell.
- **Status:** partial — fp16 op support matrix [M]: ANE-supported for matmul/linear/conv/transpose/softmax/layer_norm/tanh/sigmoid/silu/gelu/exp/log/sqrt/rsqrt/pow/relu/add/mul/div/max/select/reduces/concat/reshape/slice/tile/cast/pools/norms; NOT ANE-supported: topk, reduce_argmax, cumsum (CPU/GPU only). Preferred ANE standalone: matmul/linear/conv/transpose; standalone pointwise preferred CPU. fp32/int8/bf16 and gather/pad/SDPA still open. See probes/results/ANE.md.
- **Correction (verified):** Known-now correction: the "elementwise falls back to CPU" line is in the maderix README and describes that project's training design, not a hardware limit; elementwise, norms, softmax and LUT activations are native [S https://github.com/maderix/ANE README; 751K §5.2].
- **Findings:**
  - [S] No ANE path: int32 ops, dynamic gather/scatter, one_hot, non_zero, band_part, reduce_prod, mod, cumsum, sliding_windows, dynamic-start slice, RNN cells; topk fails RCAS on h16g and runs ~170-200x slower than estimated when Core ML places it — 751K §5.2.
  - [S] M4 limits: matmul inner dim ≤32768, any dim ≤65536 — 751K Table 5-2. SDPA attn_mask silently ignored on private path — maderix README Limitations.
  - Consequence: router, top-8, expert gather cannot run on ANE.
  - Still open: compile-and-run matrix for every Inkling op on this machine [M].

### GAP-ANE-04 (P1)
- **Question:** What are the ANE limits: max tensor dims, on-chip SRAM size, weight size per compiled program, number of programs resident?
- **Why it matters:** 26 GB of weights cannot all live on the ANE; need to know what fits (a draft model? one layer?).
- **Known now:** Unknown.
- **How to close:** Primary sources (arXiv 2606.22283, Orion 2603.06728), then binary search on compiled model size until failure.
- **Done when:** Limits table [S]+[M].
- **Status:** partial — no failure up to weight 302 MB (N=65536, cold load 8.63 s, p50 2.66 ms), K=65536, N=65536; 32 resident 5.3 MB MLModel instances loaded in 0.35 s warm, all predicted, RSS 79.2 MB. Max dims / SRAM / resident ceiling not reached; SRAM not queryable publicly. See probes/results/ANE.md.
- **Findings:**
  - [M] ioreg ane0: 16 cores, h16g, ANEVersion 208/17, board 272.
  - [S] 2 MiB per-operand on-chip threshold (HAL 0x1b8), 64 banks × 16 B, 64 KiB resident weights per NE, 16 MiB streamed; "32 MB SRAM" figure is wrong — 751K §2.1, §4.5; https://arxiv.org/abs/2606.22283 §21.1 (0x1b8=2 MB is the M1 value; 751K gives 2 MiB for M4/M6).
  - [S] ~119 compiles/process (maderix README), ~128 loaded programs, 127 in-flight per program (Bryngelson §14.5); 2402-op program compiled in 45 s (https://github.com/maderix/ANE/issues/57); Whisper encoder 80 s / 1.3 GB on M4 (751K §5.9).
  - Still open: max program size binary search [M].

### GAP-ANE-05 (P1)
- **Question:** Can ANE inputs/outputs alias GPU buffers (IOSurface) with no copy, and what is the cross-unit sync cost?
- **Why it matters:** Hybrid GPU+ANE plans are only worth it if handoff is cheap.
- **Known now:** Unknown.
- **How to close:** Prototype: IOSurface-backed MTLBuffer and ANE input; measure handoff latency and correctness.
- **Done when:** Handoff latency [M] + working sample.
- **Status:** partial
- **Findings:**
  - [S] Inkling port: ANE I/O is IOSurface-backed zero-copy CPU↔ANE, but running an ANE drafter alongside GPU decode consumed 13.4% GPU bandwidth and 214 µs sync — huggingface.co/blog/alexpospekhov/inkling-2-mini-apple-silicon; private ANE↔MTLSharedEvent path still untested (see CO-TDP.md).
  - [S] Private-path I/O is IOSurface-backed, zero-copy CPU↔ANE; uniform-size and alphabetical binding rules — https://arxiv.org/abs/2603.06728 §2.1, Table 3.
  - [S] maderix README lists GPU↔ANE demos (gpu_ane_share.m, gpu_prefill_ane_decode.m) but those files are absent at HEAD d91c984 — unverified.
  - [S] 0x1d multi-input limit did not reproduce on macOS 26.3.1/27; likely compile-cache key collision — https://github.com/maderix/ANE/issues/56.
  - Still open: no source documents ANE↔MTLSharedEvent sync; handoff latency [M].

### GAP-ANE-06 (P1)
- **Question:** What exact numerics does the ANE use (fp16 accumulate? fp32 accumulate? rounding mode)?
- **Why it matters:** Decides ladder level: drafter-only (L2) vs FAST (L4); exact mode impossible unless bit-matching cspec.
- **Known now:** Assumed fp16-only [unverified].
- **How to close:** Feed crafted inputs whose results differ by accumulation precision; compare to CPU emulation.
- **Done when:** Numerics description [M].
- **Status:** closed — ANE fp16 matmul accumulates in fp16 (not fp32) [M]: crafted 2048+2303*1 exact 4351 -> 3200 at K=2304; K sweep consistent with fp16 accumulation split into two K/2 halves; random 128x2304x128 ALL==CPU_ONLY bit-identical 16384/16384, only 772/16384 exact vs fp16(fp32ref), max abs err 39.8; final rounding RNE. Consequence: L4-only vs fp32 cspec. See probes/results/ANE.md.
- **Correction (verified):** Known-now correction: not "fp16-only"; fp16 storage and multiply with wide accumulation (Q15.16 on M4, overflow at 32768) [S 751K ch8; https://github.com/maderix/ANE/issues/55; https://arxiv.org/abs/2606.22283 ch3].
- **Findings:**
  - [S] M4: fp16 MAC accumulates in Q15.16 fixed point, overflows to +inf at |acc|≥32768 irreversibly, output rounds half away from zero, products with exponent sum ≤−17 dropped; int8 path int32 accumulator — 751K ch8 (M4 control), https://github.com/maderix/ANE/issues/55.
  - [S] M1: "fp32-class" accumulator, round-half-to-even — https://arxiv.org/abs/2606.22283 ch3. Sources disagree on rounding.
  - Conclusion holds: not IEEE, not cspec-exact; ANE placement only L2/L4. Still open: confirm on this M4 Max [M].

### GAP-ANE-07 (P1)
- **Question:** What does the private path (_ANEClient, _ANECompiler, Espresso e5rt) give beyond public Core ML: custom graphs, weight updates without recompile, lower latency?
- **Why it matters:** Decides whether the private track is worth its fragility.
- **Known now:** Prior projects claim custom graphs and training via private APIs [search-summary].
- **How to close:** Read maderix/ANE, mweinbach/ane, Orion, ANEForge code; class-dump the frameworks (read-only).
- **Done when:** Capability comparison table, each row with source.
- **Status:** closed — capability comparison table built from symbol inventory [S] + _ANEDeviceInfo [M] (each row sourced): private path adds _ANECCompile*, in-memory MIL, IOSurface/Metal aliasing, shared events/chaining, mutable weights, QoS/perf stats; e5rt 292 symbols. Private compile/evaluate behaviour remains untested and is tracked as a follow-up. See probes/results/ANE.md.
- **Findings:**
  - [S] Core ML cannot force ANE (cpuAndNeuralEngine still allows CPU; no runtime report of unit), MLComputePlan gives estimates only — https://arxiv.org/abs/2606.17090 §1, §3; https://developer.apple.com/documentation/coreml/mlcomputeunits.
  - [S] Private paths give: fixed dispatch unit, hand MIL, native SDPA/topk/argmax bridge layers, multi-procedure programs, direct eval (~10% faster), own .hwx — Bryngelson ch5-8; ane-infer.
  - [M] ObjC surface exists: _ANEInMemoryModelDescriptor +modelWithMILText:weights:optionsPlist:, _ANEChainingRequest, _ANEPerformanceStats, realtime eval behind restricted access — /private/tmp/claude-501/s/418748911588/scratchpad/prv/probe_out.txt.
  - Contested: weight reload without recompile (Orion yes on M4 Max; https://github.com/maderix/ANE/blob/main/training/m5result.md no on M5); self-built .hwx load (Bryngelson 0xe00002e2 vs issue #57 loads). Unentitled compile+eval on 26.5.2 untested (new gap).

### GAP-ANE-08 (P2)
- **Question:** How long does ANE compilation take for a layer-sized graph, and can compiled programs be cached across runs?
- **Why it matters:** Cold start and re-planning cost.
- **Known now:** Unknown.
- **How to close:** Time compile for 1, 6, 24-layer graphs; check on-disk cache behaviour.
- **Done when:** Compile times [M], cache yes/no.
- **Status:** closed — chain L=1/6/24 [M]: convert 34/84/298 ms, coremlcompiler 55/55/59 ms, .mlmodelc 5.31/7.97/7.98 MB; cold load 186/311/574 ms; warm load in fresh process ~30 ms (6-19x speedup); cache ~/Library/Caches/<exe>/com.apple.e5rt.e5bundlecache (406 MB after sweep); cold load ~28 ms/MB up to 302 MB 8.63 s. See probes/results/ANE.md.
- **Findings:**
  - [S] small kernel compile 11-14 ms, load ~1.7 ms (M5) — maderix m5result.md; ANECCompile 30-80 ms/kernel on M4 Max, 1015 ms for 24 programs — Orion §4.2.
  - [S] 2402-op program 45 s, 15 s with flags, M4 h16g macOS 26.5.2; own .hwx loads in 0.01-0.1 s [unverified] — https://github.com/maderix/ANE/issues/57.
  - [S] aned content-addressed compile cache across processes; Core ML cache keyed by process name — 751K §5.9.
  - Still open: compile times for 1/6/24-layer Inkling graphs here [M].

## B. CPU / SME2

### GAP-SME-01 (P1)
- **Question:** What is SME2 peak throughput on this M4 Max for fp32, bf16→fp32, fp16→fp32 and int8→int32 outer products, per P-core cluster?
- **Why it matters:** Decides whether CPU can share prefill or run the drafter in exact mode.
- **Known now:** SME, SME2, B16F32, F16F32, I8I32 present [M sysctl]; one study says M4 SME is fast mainly in fp32 (~2.3 TFLOPS on iPad M4) [search-summary].
- **How to close:** Microbenchmark FMOPA variants, 1..12 threads, inspect scaling per cluster.
- **Done when:** Throughput table per dtype × threads [M].
- **Status:** partial
- **Correction (verified):** Known-now correction: the ~2.3 TFLOPS figure is P+E units combined (2009+357); SME is not fp32-only, bf16/fp16→fp32 run at the same rate [S https://arxiv.org/pdf/2409.18779 Table I, §III-F].
- **Findings:**
  - [S] Base M4 per P-cluster SME unit: FP32 2009, BF16→FP32 2010, FP16→FP32 2010 GFLOPS, I8→I32 4017 GOPS, FP64 503; E-unit 357/715; FMOPA latency 4 cycles — https://arxiv.org/pdf/2409.18779 Table I.
  - [S] M4 Pro ~2006 per P unit; two P units 8375 GOPS int8, ~4195 GFLOPS — https://arxiv.org/pdf/2512.21473.
  - [E] M4 Max (2 P-clusters [M cpusperl2=6]): ~4.0 TFLOPS fp, ~8 TOPS int8. Measurement still needed.

### GAP-SME-02 (P2)
- **Question:** How many SME units exist (one per cluster?) and what does streaming-mode entry/exit cost?
- **Why it matters:** Thread placement and whether short ops are worth SME at all.
- **Known now:** Unknown.
- **How to close:** Scaling test across cores in same vs different clusters; time smstart/smstop loops.
- **Done when:** Unit count inference + switch cost [M].
- **Status:** partial
- **Findings:**
  - [S] One SME unit per CPU cluster, shared by its cores — https://arxiv.org/pdf/2409.18779 §III-F; https://arxiv.org/pdf/2512.21473.
  - [M] cpusperl2=6 with 12 P-cores → two P-clusters; [E] M4 Max has 3 SME units (2 P + 1 E).
  - [S] llama.cpp/KleidiAI hard-caps SME threads by brand string and silently falls back to NEON — https://github.com/ggml-org/llama.cpp/issues/26547.
  - Streaming-mode entry/exit cost: only unverified community figures; open.

### GAP-SME-03 (P2)
- **Question:** Can SME2 reproduce cspec rounding exactly (fp32 accumulation order, bf16 RNE)?
- **Why it matters:** Only then may CPU run ops in exact mode.
- **Known now:** Unknown.
- **How to close:** Implement one cspec op on SME2; compare bitwise with ix-ref C on vectors.
- **Done when:** Bitwise yes/no per op [M].
- **Status:** closed
- **Findings:**
  - FMOPA fp32 = fused fma chain; FMOPA fp16→fp32 = pair sum RNE then RNE add; BFMOPA bf16→fp32 = round-to-odd pair sum then round-to-odd add. Each reproduced bit-exactly by a scalar model, 256/256, 3 identical runs. Denormal/NaN inputs not yet tested. [M probes/results/CLEAN.md, ixprobe clean runs]
  - [M] FEAT_EBF16=0 on this chip; BFMOPA widens to fp32 (Hello SME). No source tests bitwise rounding. See GAP-NEW-48.

### GAP-CPU-04 (P1)
- **Question:** How fast is the plain-CPU fp64 and C-mode reference (layer-streamed) on 12 P-cores?
- **Why it matters:** Sets how many golden vectors and baseline runs are affordable.
- **Known now:** Unknown; plan guessed "a few hundred tok/s teacher-forced" [E].
- **How to close:** Measure after T-REF lands.
- **Done when:** tok/s per profile [M].
- **Status:** open
- **Findings:**
  - No reader covered this.

## C. GPU

### GAP-GPU-01 (P0)
- **Question:** Real sustained DRAM bandwidth for read, write, copy across buffer sizes 64 KB to 16 GB.
- **Why it matters:** Every speed estimate in spec/01 and spec/05 divides by this number.
- **Known now:** 546 GB/s is Apple spec [S]; plan used 480 GB/s [E].
- **How to close:** Probe P-BW.
- **Done when:** Curve [M], repeat within 3%.
- **Status:** closed
- **Findings:**
  - Clean re-run: DRAM read 510.3 ± 0.9 GB/s at 1 GB, write 418.1, copy 440.0 (3 clean runs). [M probes/results/CLEAN.md, ixprobe clean runs]
  - [unverified] M4 Max 40c community: STREAM copy ~385.5 GB/s with 128 MiB SLC flush (https://github.com/ChimdinduDenalexOrakwue/exact-decode-kernels), 512 MiB streaming read 442.6 GB/s (https://github.com/chipontix/kv-cache-bench), vs 546 spec.
  - [S] base M4 Metal STREAM ~100 of 120 GB/s (~85%) — https://arxiv.org/pdf/2502.05317.
  - [M] unprivileged bandwidth signal exists: PMP DCS BW AMCC RD/WR histograms (32 GB/s bins) — /private/tmp/claude-501/s/418748911588/scratchpad/prv/ioreport_channels.tsv. P-BW curve still needed.

### GAP-GPU-02 (P1)
- **Question:** Size and behaviour of the system-level cache (SLC) on M4 Max.
- **Why it matters:** Whether small hot tensors (router, controllers, norms) can stay cache-resident; affects kernel ordering.
- **Known now:** Unknown.
- **How to close:** Knee in P-BW curve; read primary sources if any.
- **Done when:** SLC size estimate with method [M].
- **Status:** partial
- **Findings:**
  - Clean re-run: read ≥ 840 GB/s through 40 MB, 794 at 48 MB, 698 at 64 MB → cache effect ~40–64 MB (working-set curve, not a direct size). [M probes/results/CLEAN.md, ixprobe clean runs]
  - No primary die-shot or measured SLC size; spec databases say 48 MB [unverified]. Close with the P-BW knee.

### GAP-GPU-03 (P0)
- **Question:** Is bf16 simdgroup-matrix math native on M4 or emulated, and what are fp16 vs bf16 peaks?
- **Why it matters:** Prefill speed and D3 decision (bf16 vs half MMA inputs).
- **Known now:** Unknown.
- **How to close:** Probe P-MMA for each dtype.
- **Done when:** Peak TFLOPS per dtype [M].
- **Status:** closed
- **Findings:**
  - bf16 EXISTS: `bfloat` scalar (RNE conversion) and `simdgroup_bfloat8x8` compile and run under MSL 3.1/3.2/4.0; earlier "no bf16" tested the wrong name `bfloat16`. fp16/fp32 simdgroup MMA ≈ 15.6 TFLOPS (8 accumulators). bf16 MMA throughput still to measure. [M probes/results/CLEAN.md, ixprobe clean runs]
  - [S] simdgroup_bfloat8x8 since MSL 3.1; MLX steel GEMM BF16 7839 vs FP16 8011 eGFLOP/s (M4 Pro, chip not re-verified) — https://arxiv.org/pdf/2612.03052.
  - [unverified] M4 scalar bf16≈fp16≈0.9×fp32 — https://github.com/deepsweet/metal-fp32-bf16-fp16; half accumulator in simdgroup_matrix accumulates in fp16 — https://github.com/v-code01/silent-fp16.
  - [S] M4 Max fp16 MPP peak 14.8 TFLOP/s — https://arxiv.org/pdf/2606.12765. Direct bf16 vs fp16 simdgroup peak on M4 Max not measured.

### GAP-GPU-04 (P1)
- **Question:** What does the Metal 4 tensor API / Metal Performance Primitives accelerate on M4 (no M5 neural accelerators)?
- **Why it matters:** Whether to use it or write simdgroup kernels.
- **Known now:** Search-summary says M5 tensor cores are the big lever; M4 unknown.
- **How to close:** Read Apple Metal 4 docs; benchmark MPP matmul vs hand kernel.
- **Done when:** Decision table with numbers [M]+[S].
- **Status:** partial
- **Findings:**
  - [S] MPP matmul2d runs on the shader cores (no matrix unit on M4); 1.05-1.21x over simdgroup_matrix; fp16 peak 14.8 TFLOP/s at 2048³; fp8 E4M3 emulated (0.94x fp16); accumulator ≥fp32; tensor_inline needs 128 B inner-stride alignment and slice() does not offset reads — https://arxiv.org/pdf/2606.12765.
  - [M] Xcode 26.6 rejects -std=metal4.1; local MPPTensorOpsMatMul2d.h has bfloat and int4 rows, no fp8/fp4.
  - Decision: hand simdgroup kernels lose ≤~20% vs MPP; no low-precision speedup on M4. Own benchmark still to do.

### GAP-GPU-05 (P0)
- **Question:** Barrier, dispatch and command-buffer commit→complete latency.
- **Why it matters:** ~365 barrier groups per token [E] × latency = big part of decode time.
- **Known now:** Plan assumed ~5 µs per group [E].
- **How to close:** Probe P-BAR.
- **Done when:** Latency distribution [M].
- **Status:** closed
- **Findings:**
  - Clean: empty dispatch 1.19 ± 0.02 µs, dispatch+barrier 0.79 µs, commit→complete p50 98.0 ± 1.4 µs (5/5 clean). Earlier unclean values were ~35% lower; cause unknown. [M probes/results/CLEAN.md, ixprobe clean runs]
  - [unverified, M1 Pro] dispatch ~2.4 us, commit→complete 2.65 us/dispatch; GPU lowers clock under light load — https://github.com/sady4850/metal-cost-probe.
  - [unverified, base M4] queued tiny kernel ~2-5 us, isolated launch+wait 191-530 us — https://github.com/Bakalala/metal-arena.
  - Claimed, not confirmed: rflx-infer zero-barrier serial encoder +37.8% on M4 Max (https://huggingface.co/blog/reflexivity/fast-inkling-2-mini-1m-context-on-metal-and-cuda). No M4 Max measurement.

### GAP-GPU-06 (P0)
- **Question:** macOS GPU watchdog: longest command buffer before the system kills it, with display on and off.
- **Why it matters:** Long prefill and 512K runs must be chunked under it.
- **Known now:** Unknown.
- **How to close:** Probe P-WD with growing busy kernels.
- **Done when:** Limit [M] per display state.
- **Status:** partial
- **Findings:**
  - [S] Apple: timeout = CB ran too long or waited too long on an event; repeated → accessRevoked; no number published — https://developer.apple.com/documentation/metal/mtlcommandbuffererror-swift.struct/code/timeout.
  - [S] ImpactingInteractivity watchdog fires while display active; MLX workaround env AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1 — https://github.com/ml-explore/mlx/issues/3267. Event waits abort ~5 s (M1) — https://github.com/JuliaGPU/Metal.jl/pull/1098. macOS 27 second Metal process → SubmissionsIgnored — https://github.com/jundot/omlx/issues/3706.
  - Still open: limit on M4 Max display on/off [M].

### GAP-GPU-07 (P0)
- **Question:** Float behaviour of Metal on M4: denormal flush, fma contraction, fast-math defaults, precision of exp/tanh/rsqrt intrinsics, determinism of simd_sum order.
- **Why it matters:** cspec must match it or override it; bit-exactness depends on all of these.
- **Known now:** Unknown.
- **How to close:** Crafted-input kernels vs CPU reference; compile with and without fast math.
- **Done when:** Behaviour table [M].
- **Status:** partial
- **Findings:**
  - fp32 denormals are FLUSHED to zero in safe, relaxed and fast modes (inputs and results). Earlier "preserved" result was wrong. Remaining: simd_sum order determinism. [M probes/results/CLEAN.md, ixprobe clean runs]
  - [S] MSL 4.1: -fmetal-math-mode and -fmetal-math-fp32-functions default to fast; safe still sets contract on; denormals may be flushed (FP32 denormals listed only for Apple11, so Apple9 flushes); sign of flushed zero undefined; RTE or RTZ allowed; fast tanh = (t−1)/(t+1), t=exp(2x) — https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf §1.6.3, §8.1-8.6; https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf p5.
  - Required flags: -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -ffp-contract=off. Bit behaviour on this chip still to measure [M].

### GAP-GPU-08 (P0)
- **Question:** Are simdgroup-matrix results deterministic and row-independent (output row r depends only on input row r)?
- **Why it matters:** Theorem R2 assumes it; batch invariance depends on it.
- **Known now:** Assumed [E].
- **How to close:** Randomized test: vary other rows, check row r bits.
- **Done when:** Yes/no [M].
- **Status:** partial
- **Findings:**
  - [S] MSL leaves simdgroup_matrix element-to-thread mapping and reduction order unspecified; Rigel recovered the MPP 8x8 fragment layout on M4 Max — https://arxiv.org/pdf/2606.12765.
  - [unverified, M2 Max] fp32 simdgroup MMA reordering broke exact spec decode in 2/16 runs over 48 Inkling visits — https://github.com/saurabhghatnekar/metal-megakernel/issues/4.
  - Randomized row-independence test still needed [M].

### GAP-GPU-09 (P1)
- **Question:** Threadgroup memory size, max threads, occupancy rules on M4 Max.
- **Why it matters:** Tile-size search space.
- **Known now:** Unknown for M4 specifically.
- **How to close:** Query device properties; read Metal feature set tables.
- **Done when:** Table [S]+[M].
- **Status:** partial
- **Findings:**
  - [M] maxThreadgroupMemoryLength 32768, maxThreadsPerThreadgroup 1024, Apple9, applegpu_g16s; ioreg: num_cores 40, num_gps 16, num_mgpus 4, usc_gen 3, gpu_gen 16 — /private/tmp/claude-501/s/418748911588/scratchpad/hw/probe/dev.swift; /private/tmp/claude-501/s/418748911588/scratchpad/prv/probe_out.txt.
  - [S] TG memory alignment 16 B — Metal Feature Set Tables p6. Occupancy/register-file rules unpublished: open.

### GAP-GPU-10 (P3)
- **Question:** What machine code does the Metal compiler emit for our kernels (G16 ISA)?
- **Why it matters:** Hand-tuning without seeing output is guesswork.
- **Known now:** G13 (M1) disassembler exists (dougallj/applegpu); G16 undocumented [search-summary].
- **How to close:** Extract compiled binaries from binary archives; try applegpu; document what is decodable.
- **Done when:** Feasibility report.
- **Status:** partial
- **Correction (verified):** Known-now correction: "G16 undocumented" confirmed; device string is applegpu_g16s ("s" variant), key tooling on it [M].
- **Findings:**
  - [M] metal-arch reports applegpu_g16s.
  - [S] dougallj/applegpu covers G13 only; Asahi lists M4 Pro/Max GPU as TBA — https://github.com/dougallj/applegpu; https://github.com/AsahiLinux/docs/blob/HEAD/docs/platform/feature-support/m4.md.
  - Lead, untested: AGXCompilerCore exports AIRNTEmitAssembly.

### GAP-GPU-11 (P0)
- **Question:** objc2-metal (Rust bindings) coverage of Metal 4: MTL4CommandQueue, argument tables, residency sets, binary archives.
- **Why it matters:** Host crate choice for ix-metal.
- **Known now:** Unknown.
- **How to close:** Read crate source/docs; compile a probe.
- **Done when:** Coverage list + gaps.
- **Status:** closed
- **Findings:**
  - [S] objc2-metal 0.3.2 (latest, 2025-10-04) covers MTL4CommandQueue/CommandBuffer/CommandAllocator/ArgumentTable/ComputeCommandEncoder/Compiler/Archive/CounterHeap, MTLResidencySet, MTLBinaryArchive, MTLTensor, MTLSharedEvent; MTLDevice has newMTL4CommandQueue, newArgumentTableWithDescriptor, newResidencySetWithDescriptor, newTensorWithDescriptor, newBufferWithBytesNoCopy — https://docs.rs/objc2-metal/0.3.2/objc2_metal/all.html; https://crates.io/api/v1/crates/objc2-metal.
  - Gap: MTLTensorDataType lacks OS 26.4 int4/uint4; git main (Xcode 27 SDK) unreleased; most methods unsafe.
  - Claimed, not confirmed: MTL4 command buffers do not retain resources / all resources untracked (Apple doc not opened by the verifier).

### GAP-GPU-12 (P0)
- **Question:** GPU-wired memory cap at default iogpu.wired_limit_mb=0: exact bytes.
- **Why it matters:** Memory budget for weights + KV + captures.
- **Known now:** "~75% of RAM" is folklore [E].
- **How to close:** Allocate-until-fail probe.
- **Done when:** Cap in bytes [M].
- **Status:** partial
- **Findings:**
  - [M] recommendedMaxWorkingSetSize = 55,662,788,608 B (51.84 GiB, 81.0% of 64 GiB); maxBufferLength = 41,747,087,360 B (38.88 GiB).
  - [S] M5 Max 128 GB: wired_limit_mb=0 → 107.52 GiB (84%) — https://github.com/evanwtf/local-llm/issues/30.
  - Still open: IOGPU wired cap by allocate-until-fail [M].

## D. Shared memory and co-execution

### GAP-CO-01 (P0)
- **Question:** How much does each unit (GPU, CPU-SME2, ANE) slow the others when running at the same time?
- **Why it matters:** Hybrid plans can be slower than GPU-only if they fight for bandwidth.
- **Known now:** No data.
- **How to close:** Run each probe alone and in pairs/triples; record slowdown matrix.
- **Done when:** 3×3 slowdown matrix [M].
- **Status:** partial
- **Findings:**
  - [M] this Mac all-three 10 s: GPU half-MMA 15.61→14.99 TFLOPS (−4.0%), CPU SME f16 8.43→8.40 (−0.4%), ANE matmul 9.51→10.64 (no slowdown); SoC rails GPU 83.2 W + CPU 8.6 W + ANE 2.2 W + DRAM 1.4 W ≈ 95 W vs GPU-alone 77.5 W — probes/results/CO-TDP.md, TDP-*.txt.
  - [M] shared-DRAM contention: GPU 1 GiB read 510.4 GB/s alone → 384.9 GB/s (−24.6%) while ANE streams 302 MB weights (13.7 TFLOPS, ~107 GB/s); ANE unchanged 13.67→13.80 TFLOPS — probes/results/CO-TDP.md.
  - [S] community evidence that coupling is shared DRAM, not power/clock: FusionML decode cannot benefit (bandwidth-bound) and prefill CPU+GPU row-split gives 1.15–1.38× (arXiv 2607.22785); MacPaw concurrent ANE+GPU weight reads add only 5/11/5% bandwidth on M2/M3/M4 Pro (research.macpaw.com); alexpospekhov Inkling port: ANE drafter cut GPU BW 13.4%, GPU 337.1→291.9 GB/s (−15.5%) vs ANE −1.2% (huggingface.co/blog/alexpospekhov/inkling-2-mini-apple-silicon, DECISION_LOG.md); Anemll M6 contention is DRAM not power/clock, GPU stays 1735 MHz, ANE slows 30–45% after ~4 min heat; dual-path GPU+ANE −15% both (github.com/MidasMulli/dual-path-inference).
  - [S] M4 Pro: SME and CPU compute near-additive (2.92+1.85→4.27 TFLOP/s fp16) but read bandwidth is not (CPU 247, SME 224 GB/s, mixed no higher) — https://arxiv.org/pdf/2606.16332.
  - No source on GPU/ANE co-run slowdown on M4 Max.

### GAP-CO-02 (P1)
- **Question:** Cross-unit sync latency (GPU→CPU event, CPU→GPU, ANE↔GPU).
- **Why it matters:** Run-ahead depth and whether fine-grained handoff is possible.
- **Known now:** Unknown.
- **How to close:** Ping-pong probes.
- **Done when:** Latencies [M].
- **Status:** partial — local CPU↔GPU sync p50 ~71 µs (commit→complete p50 72 µs) and ANE Core ML floor ~120 µs measured [M]; web ANE sync 214 µs (Inkling port) and ANE startup 0.20–0.27 ms/call (M6) [S]; ANE↔GPU hardware event path still untested. See probes/results/CO.md, CO-TDP.md.
- **Findings:**
  - CPU↔GPU shared-event round trip p50 83–105 µs (3 clean runs). ANE↔GPU not measured. [M probes/results/CLEAN.md, ixprobe clean runs]
  - [M] CPU↔GPU MTLSharedEvent roundtrip p50 70.9 µs / p90 96.9 / p99 130.1 µs (500 samples); empty commit→complete p50 72.0 µs; in-encoder dispatch+memoryBarrier 0.68 µs — probes/results/CO.md, probes/sync.swift, probes/lat.swift.
  - [M] smallest ANE-preferred Core ML graph (transpose 1×128×2304) p50 119.9 µs / p99 141 µs (2000 runs); CPU tiny-graph floor ~30 µs; includes host/I/O — probes/results/ANE.md, ANE-dispatch.txt.
  - [S] alexpospekhov Inkling port reports ANE took 13.4% GPU BW + 214 µs sync when run alongside GPU; Anemll M6 ANE fixed start-up 0.20–0.27 ms/call; MacPaw/FusionML report ANE dispatch overhead excludes layer-granularity splitting (CO-TDP.md).
  - No latency source. Related: GPU event waits abort ~5 s (M1) — https://github.com/JuliaGPU/Metal.jl/pull/1098.

### GAP-CO-03 (P1)
- **Question:** Power/thermal limits when all units run: does the GPU clock drop when CPU or ANE load rises?
- **Why it matters:** Laptop; sustained numbers matter more than burst.
- **Known now:** Unknown.
- **How to close:** IOReport power + clocks during co-execution runs.
- **Done when:** Curves [M].
- **Status:** partial
- **Findings:**
  - [M] 10 s all-three load (GPU MMA + 12-thread SME + ANE matmul): SoC rails GPU 83.2 W, CPU 8.6 W, ANE 2.2 W, DRAM 1.4 W ≈ 95 W; GPU 14.99 TFLOPS (−4.0%), SME 8.40 (−0.4%), ANE 10.64 (no slowdown). Solo: GPU 77.5 W (15.61 TFLOPS), ANE 2.0 W (9.51 TFLOPS), SME 7.6 W CPU (8.43 TFLOPS) — CO-TDP.md.
  - [M] clean 30 s AC GPU-only MMA 15.56 TFLOPS stable (no throttling over 30 s); 10 s all-unit burst is not a thermal soak — PERF-02/CO-TDP.md.
  - [S] M4 Max 16" TDP: CPU 57 W PL2 / 50 W PL1 sustained, GPU 75 W TDP, 140 W adapter, system ~144 W peak then ~120 W sustained, cooling limits simultaneous CPU+GPU (notebookcheck review); Mac Studio M4 Max max 145 W (Apple); Low Power caps GPU ~33% / CPU ~80%; 14" throttles 10–20% (MacRumors). Anemll M6: ANE slows 30–45% after ~4 min continuous heat, GPU does not; coupling follows DRAM not power/clock — still need a 10+ min M4 Max soak.
  - [M] unprivileged channels exist for the measurement: GPUPH and GPU_CLTM P-state residency, GPU Throttler Counters, 13 ANE_THROTTLE rows, Energy Model GPU/ANE/CPU — /private/tmp/claude-501/s/418748911588/scratchpad/prv/ioreport_channels.tsv.
  - [S] M4 Max GPU rail ~42 W sustained matmul; short kernels clock-bimodal (4.65 vs 6.5 TFLOP/s at 512³) — https://arxiv.org/pdf/2606.12765. Measurement not run.

## E. Model correctness

### GAP-MOD-01 (P0)
- **Question:** Is refmath.md exactly right? Every equation checked against SGLang source line by line.
- **Why it matters:** It is the spec for kernels and proofs; one wrong equation poisons everything.
- **Known now:** Written by an agent; spot-checked; red-team errata listed in PLAN_FINAL §16, not folded in.
- **How to close:** Packet: line-by-line audit with file:line citations; fold errata; second independent audit.
- **Done when:** refmath v1.1 with every equation cited and two sign-offs.
- **Status:** partial
- **Findings:**
  - [S] llama.cpp master @7eac9b583139229f67dffd2c5d50f007d6ced695 (src/models/inkling2.cpp) checked against refmath L3, L4, L7-L9, L12, L14-L17, Q1, X1, §5: no semantic contradiction; only numeric difference: L2 clip t·x/max(|x|,t) with no +1e-6 (inkling2.cpp L179-180). llama.cpp is not a bitwise oracle (f32 activations, no W4A4).
  - [S] HF transformers is an independent second implementation: graph agrees; numerics differ (no activation quant W4A16, bf16-rounded lm_head logits L1599, eager attention with bf16 probabilities L642-644); HF integration goldens came from SGLang with experts dequantized to bf16, atol 1.5 — https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/models/inkling2/modeling_inkling2.py; https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/tests/models/inkling2_loop/test_modeling_inkling2_loop.py#L384-L494.
  - Still open: full line-by-line check of every refmath equation against SGLang.

### GAP-MOD-02 (P0)
- **Question:** NVFP4 nibble order, E4M3 scale layout, per-tensor amax and outer_scale_denominator semantics.
- **Why it matters:** Wrong decode = garbage weights.
- **Known now:** Unresolved.
- **How to close:** Read SGLang/ModelOpt dequant code; decode a tensor and compare to MLX/llama.cpp dequant.
- **Done when:** Decode function + cross-check [M].
- **Status:** partial
- **Findings:**
  - [S] Outer scale = amax[e]/outer_scale_denominator (amax F32[num_experts], denominator F32[1]) — /private/tmp/claude-501/s/418748911588/scratchpad/sgl/inkling2_moe.py:229-230, 407; vLLM moe.py:213-219 @8cd19a63.
  - [S] Weight nibble order low = even element, E2M1 table (0,.5,1,1.5,2,3,4,6) sign bit 3, one E4M3 scale per 16 values: llama.cpp conversion/inkling2.py L42-53 @7eac9b583139229f67dffd2c5d50f007d6ced695 (also rejects sign-bit or 0x7F block scales, L69); HF https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/core_model_loading.py#L836-L873; MacInfer reports bit-for-bit match with transformers 5.24.1 — https://github.com/macinfer/macinfer/blob/main/docs/adr/ADR-067-inkling-2-mini-cpu-reference.md; Inkling-2-Small byte study 1,589,011 vectors [unverified, Small] — https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/9.
  - [S] TML 4-bit blog: FP4 ±{0,.5,1,1.5,2,3,4,6}, E4M3 per 16, FP32 outer, per-expert outer scales for weights — https://thinkingmachines.ai/blog/end-to-end-4-bit-training/.
  - [S] NVFP4 values without outer scale are exact in FP16; integer e4m3 decode bitwise equal to torch for all 256 codes; one port applied the outer scale as its reciprocal — https://github.com/sgl-project/sglang/pull/54500, /pull/54496, /pull/53269. No E4M3 0x7F code in the release (MacInfer ADR-069).
  - [S] ggml NVFP4 block is 64 weights (4 UE4M3 + 32 B), low nibbles of 8 bytes then high — Metal dequantize.h L414-450 @7eac9b583139229f67dffd2c5d50f007d6ced695. GGUF layout is not the safetensors layout.
  - Claimed, not confirmed: MLX fallback divides global_scale/2688 in bf16 (not found in mlx ops.cpp).
  - Still open: byte-level decode of Base weights [M].

### GAP-MOD-03 (P0)
- **Question:** MXFP8 (layers 20–23) scale layout and dtype.
- **Why it matters:** Same.
- **Known now:** Unresolved.
- **How to close:** Same method.
- **Done when:** Same.
- **Status:** partial
- **Findings:**
  - [S] MXFP8 = E4M3 × 2^(ue8m0−127), one scale per (row, 32 cols), no row replication: HF https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/core_model_loading.py#L866-L869; llama.cpp asserts stored block (1,32), warns on [32,32], UE8M0 255 = NaN (conversion/inkling2.py L55-62, L175-182 @7eac9b583139229f67dffd2c5d50f007d6ced695); MacInfer ADR-066: 8,211,456 B per expert, fits Metal 4 matmul2d as stored.
  - [S] w13 de-interleaved after dequant (Interleave(dim=1)) — https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/conversion_mapping.py#L3030-L3054.
  - [S] SGLang SM12x MXFP8 MMA reads raw UE8M0 scales, FP32 top-8 reduction rounded to BF16; software FP32→E4M3 RNE bit-exact over ~4.8M values; MXFP8 layers round differently when row count changes — https://github.com/sgl-project/sglang/pull/53369, /pull/53790, /pull/58881.
  - [S] ggml has no MXFP8 type: converters dequantize (BF16 exact, Q8_0 lossy); unsloth UD-Q8_K_XL holds no 8-bit tensor — https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/29.
  - Still open: [M] decode of layers 20-23.

### GAP-MOD-04 (P0)
- **Question:** BOS handling, tokenizer edge cases (tiktoken vs tokenizer.json), special tokens in Base.
- **Why it matters:** Wrong first token shifts everything.
- **Known now:** Special tokens listed [M tokenizer_config]; BOS behaviour unknown.
- **How to close:** Compare HF tokenizer vs tiktoken on 10K docs; check SGLang request path.
- **Done when:** Parity report.
- **Status:** partial
- **Correction (verified):** Known-now correction: "BOS behaviour unknown" is answered: do not prepend BOS to Base [S tinker-cookbook tokenizer_utils.py @b5432cbd].
- **Findings:**
  - [S] Base was pretrained WITHOUT BOS; <|endoftext|> (199999) is the only special token seen in pretraining; tokenizer family h200k_base_chat — https://github.com/thinking-machines-lab/tinker-cookbook/blob/b5432cbdc486b0e5615905331cdb80f0fabdb369/tinker_cookbook/tokenizer_utils.py (_NO_BOS_MODELS); skills/inkling/SKILL.md.
  - [S] Base generation_config eos 199999, pad 199998, temperature 1.0; no chat template; instruct eos 200006 — https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/resolve/main/generation_config.json; https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/8.
  - [S] tokenizer.json ignore_merges=true; without it 337 vocab entries unreachable, "def f(*args, **kwargs):" → 12 tokens instead of 10; fixed by llama.cpp #32799 — https://github.com/ggml-org/llama.cpp/issues/32798, https://github.com/ggml-org/llama.cpp/pull/32799. llama.cpp converter sets add_bos=False (conversion L258).
  - Claimed, not confirmed: GGUF special_eos_id warning and size==vocab_size_unpadded check (#33091/#32732).
  - Still open: tiktoken vs tokenizer.json parity.

### GAP-MOD-05 (P0)
- **Question:** Short-conv dtype, state layout and index convention (static_w row order; weight_proj input-dependence).
- **Why it matters:** Off-by-one in conv = silent drift.
- **Known now:** Flagged as ambiguous in refmath.
- **How to close:** Read inkling2_sconv.py, sconv.py; test against dumps.
- **Done when:** Resolved convention with citation.
- **Status:** partial
- **Findings:**
  - [S] llama.cpp: static_w flipped/transposed so last tap = current token; dynamic per-head taps lag 0 = current token; scale 1/sqrt(n_conv+1) static, 1/sqrt(2n_conv+1) dynamic, after residual add; one state per slot of 3 × 6656 channels (K 1024, V 1024, attn_out 2304, ffn_out 2304); input-dependent taps only on global K/V (SWA passes dynamic=nullptr, inkling2.cpp L366-369) — src/models/inkling2.cpp L62-79, L217-269; conversion L321-325 @7eac9b583139229f67dffd2c5d50f007d6ced695; https://github.com/ggml-org/llama.cpp/pull/33060.
  - [S] HF agrees: static conv f32, (conv+res)/sqrt5; dynamic static_weight[0] = current token, (conv+res)/3; per-visit conv state at cache offset num_hidden_layers + (p−1)·12 − loop_start — https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/models/inkling2/modeling_inkling2.py#L347-L515.
  - [S] vLLM: one InklingConvState per visit, 4 streams head-major; state written and read in the same launch (race, #70043); ring slot=(idx+1)*W+(pos&(W−1)), 832 raw width padded to 1024 — vLLM sconv.py:1-80 @8cd19a63; https://github.com/vllm-project/vllm/pull/70988.
  - [S] In-place state read is safe only if one thread walks the sequence; prefill must copy old state — https://github.com/ggml-org/llama.cpp/pull/33504, /pull/33595. SGLang CUDA sconv uses int64 offsets, decode needs 4 B-aligned rows — https://github.com/sgl-project/sglang/pull/56693, /issues/60060.
  - Claimed, not confirmed (wrong): SGLang "decode epilogue fuses MLP conv + residual" — #55904/#58371 fuse in the prefill/extend epilogue; decode unchanged.
  - Still open: [M] check against SGLang dumps.

### GAP-MOD-06 (P0)
- **Question:** Attention residual details: block boundaries, normalize-values, output_query, cross-pass queries usage per pass.
- **Why it matters:** Core of the Goodfire decomposition.
- **Known now:** Partly from Goodfire text + SGLang; not independently verified.
- **How to close:** Read inkling2_attn_res kernel source + Goodfire appendix.
- **Done when:** Equations confirmed with citations.
- **Status:** closed
- **Findings:**
  - [S] Goodfire appendix equations match SGLang ffc106df line by line: depth-mix logits (q·H^−0.5·x)·rsqrt(mean(x²)+1e-6), normalized values, f32 output, sublayer input RMSNorm(mix), v0 = embed_norm(e); pass restart from (blocks=[v0], partial=v1); bank [B2^(t−1), B3^(t−1)]; message query rows (queries[0::2], kv[0::2], kv[1::2], queries[1::2]) = Q,K,V,MoE; local layers split into 3 Q/K/V streams in passes ≥2; controller (1−tanh(forget·h))·d + tanh(gain·h)·m, h = bf16(down·[rmsn(d);rmsn(m)]); 3 queries on global layers (31 attention readers); no zero running-sum source at block start; o_w is post-sconv — https://github.com/sgl-project/sglang/blob/ffc106df9d1c59cc5e950f26fb728d363344e635/python/sglang/srt/models/inkling_common/inkling2_attn_res.py; models/inkling2.py:122-136,166,206; kernels/ops/elementwise/inkling2_loop.py:149,186-187; inkling_common/inkling2_loop.py:40.
  - [S] Independent agreement: llama.cpp (block boundary at l%6==0, weightless RMSNorm eps 1e-6, SWA 1 query / global 3, inkling2.cpp L183-215, L417-429; inkling2-loop.cpp L93-114 @7eac9b583139229f67dffd2c5d50f007d6ced695), HF (https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/models/inkling2_loop/modular_inkling2_loop.py#L193-L217, #L496-L589), vLLM (#69028; FP32 merge, no FMA, ops/loop.py:154).
  - [S] SGLang kernel rounding points: RMSNorm __fdiv_rn(v,2304.0f), AttnRes stats × 1.0f/2304.0f, scale by inv_sum after sum — https://github.com/sgl-project/sglang/pull/53299.

### GAP-MOD-07 (P0)
- **Question:** Do llama.cpp (ggml-org GGUF) and MLX (mlx-lm PR #2086) load the BASE checkpoint and run 3 passes correctly?
- **Why it matters:** They are baseline B2 and the provisional microscope.
- **Known now:** Ports exist for instruct [M HF search]; Base untested; MLX PR unmerged [per plan].
- **How to close:** Try both; compare logits between them.
- **Done when:** Loads yes/no + logit agreement [M].
- **Status:** partial
- **Correction (verified):** Known-now correction: "Base untested" is out of date: Base GGUFs and MLX conversions exist and MLX runs Base (third-party); not run here [S https://huggingface.co/pratikgx/Inkling-2-Mini-Base-MLX-4bit; conversion/inkling2.py L339 @7eac9b58].
- **Findings:**
  - [S] llama.cpp loads Base by construction: Base config architectures [Inkling2LoopForConditionalGeneration], model_type inkling2_loop; converter registers it (conversion/inkling2.py L339 @7eac9b583139229f67dffd2c5d50f007d6ced695); loader requires ≥2 passes for non-varloop and builds 48 slots (inkling2-loop.cpp L18-30). Needs a build with https://github.com/ggml-org/llama.cpp/pull/32704 (else PPL 130).
  - [S] Base GGUF/MLX conversions exist: bartowski/Inkling-2-Mini-Base-GGUF (inkling2_loop, b13119), jan1k/Inkling-2-Mini-Base-NVFP4-GGUF (PPL 6.3314 vs BF16 6.3104 [unverified]), AtomicChat, lyraaaa, pratikgx MLX 4/8-bit, hizkifw MLX GPTQ — https://huggingface.co/api/models?search=Inkling-2-Mini-Base.
  - [S] MLX: pratikgx ran Base on mlx-lm 0.32.3.dev28+ge2b5bbd3b (PR #2086 build): "Paris", few-shot/code/needle pass, official weights 31.77 tok/s at 512 tokens on M5 Pro; hizkifw reports Base PPL 7.24 (NLL 1.9795) — https://huggingface.co/pratikgx/Inkling-2-Mini-Base-MLX-4bit; https://huggingface.co/hizkifw/Inkling-2-Mini-Base-MLX-3bit-GPTQ. mlx-lm PR #2086 still OPEN (head 7768808).
  - [S] instruct llama.cpp PPL datapoints: wikitext IQ4_NL CUDA 6.7620 (#32710), UD-Q8_K_XL CPU 8.1853 c512/16 chunks (#32789), "should be 7.6531" (#32704).
  - Still open: load + logit agreement on this Mac [M].

### GAP-MOD-08 (P1)
- **Question:** Does an official reference (HF transformers modeling code for inkling2_loop) exist and run on CPU?
- **Why it matters:** A third independent reference for cross-checking.
- **Known now:** config says AutoModelForMultimodalLM, library transformers [M]; whether the class is in a transformers release: unknown.
- **How to close:** Check transformers repo/releases.
- **Done when:** Yes/no + version.
- **Status:** closed
- **Correction (verified):** Known-now correction: the class is in a release (transformers v5.24.0+) [S https://github.com/huggingface/transformers/releases/tag/v5.24.0].
- **Findings:**
  - [S] Yes: transformers ships model_type inkling2_loop (models/inkling2_loop/{configuration,modeling,modular}_inkling2_loop.py on models/inkling2), added by PR #51050 (merged 2026-11-21), first release v5.24.0, absent at v5.23.0, present through v5.27.1 — https://github.com/huggingface/transformers/pull/51050; https://github.com/huggingface/transformers/releases/tag/v5.24.0; also nnsight blog https://nnsight.net/blog/2026/11/20/opening-the-box-of-inkling-2-mini-using-nnsight-ndif/.
  - [S] Pure-PyTorch fallbacks everywhere; experts dequantized to bf16 at load (~50 GiB per test comment, 46.2 GiB per PR #51062) — https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/tests/models/inkling2_loop/test_modeling_inkling2_loop.py#L384-L494.
  - Use as a graph-level oracle, not bit-level (see GAP-MOD-01). CPU run on this Mac not measured: tracked in GAP-COM-02.

### GAP-MOD-09 (P1)
- **Question:** Numerics of the official SGLang path (W4A4 activation quantisation per backend, reduction trees per GPU arch).
- **Why it matters:** Defines the gap we can only measure (C-mode vs official).
- **Known now:** Partly read by red team (MOE:404-414 etc.) [S].
- **How to close:** Read all MoE/linear backends; pick the CUDA-day backend.
- **Done when:** Profile-S description.
- **Status:** partial
- **Findings:**
  - [S] Training used quantized expert forwards: NVFP4 with Four Over Six per-token activation scales, per-expert weight scales, last 1/6 layers MXFP8, pretraining through RL — https://thinkingmachines.ai/blog/end-to-end-4-bit-training/; https://thinkingmachines.ai/news/inkling-2-mini/ (also Mini discussion #4, aurick).
  - [S] Base hf_quant_config: activation per_token amax, block 16, E4M3, nearest, fouroversix_mae; MXFP8 block 32 ue8m0, weight_block_shape [32,32]; unembed fwd_output_dtype float32 — https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/resolve/main/hf_quant_config.json. SGLang static L2 act scale 6·448/(4·25·route_scale) (inkling2_moe.py:406).
  - [S] vLLM Blackwell W4A4: per-token global scale amax/1536, per-16 choose 6.0- or 4.0-based e4m3 scale by smaller abs error, tie keeps 6; MXFP8 act amax/448 per 32; Hopper uses bf16 activations (W4A16) so "official numerics" differ per GPU arch; fp32 combine rounded once to bf16; SiTU softcap tanh.approx.f32 — vLLM nvfp4.py:5,238-240, mxfp8.py:17, moe.py:318-325, activation.py:52 @8cd19a63; https://github.com/vllm-project/vllm/issues/71430.
  - [S] Determinism needs one kernel config for every batch size; each batch-dependent gate costs KL 1.5e-4..5.8e-3; checkpoint is noise-sensitive (0.015 mean abs dlogprob same-server repeats; 0.175 from a BF16 GEMM backend swap; MXFP8 KV diverges greedy at near ties) — https://github.com/sgl-project/sglang/pull/54044, /pull/57969, /pull/53299, /pull/53306.
  - Claimed, not confirmed: training-time KV was MXFP8 (Reddit via unsloth #9).
  - Still open: exact fouroversix_mae rule and SGLang reduction trees per arch.

### GAP-MOD-10 (P3)
- **Question:** Vision tower behaviour on Base.
- **Why it matters:** Out of scope v1, but Base is image-text; image prompts may matter later.
- **Known now:** Ignored.
- **How to close:** Defer; read inkling2_vision.py when needed.
- **Done when:** —
- **Status:** open
- **Findings:**
  - No reader covered this.

## F. Goodfire work

### GAP-GF-01 (P0)
- **Question:** Full content of the Goodfire post incl. appendix, every figure, every dataset and setting.
- **Why it matters:** Reproduction target.
- **Known now:** I read ~9K of ~32K chars; subagent read rest.
- **How to close:** Read fully; extract each experiment into a reproduction card.
- **Done when:** One card per figure.
- **Status:** closed
- **Findings:**
  - [S] Full Goodfire post read incl. appendix, 9 figures: FineWeb; information-flow/d2027/gap analyses on 13,233 tokens from 400 docs; lenses evaluated on 1,250 docs, tuned lens trained on 23,750 docs; weight-space: 3,538,944 MoE w2 columns × 104 readers (56 depth-wise + 48 cross-loop), |cos|≥0.30 (top 0.001%) → 3,490 pairs; d2027 mean RMS-normalized +32.4 (46% of squared norm); Fig 9 compares logit, tuned, Jacobian (J) and coda lenses — https://www.goodfire.com/research/interpreting-inkling-2-mini. Reproduction cards: docs/research/notes/tml-primary.md §2.
  - Claimed, not confirmed: gap contributions 17/19/11/6%, top-5 coords 60/62/32/30%, L18 MoE +82 on d2027.

### GAP-GF-02 (P0)
- **Question:** Did Goodfire release code, data, SAEs or lens weights?
- **Why it matters:** Saves work and enables exact comparison.
- **Known now:** Unknown.
- **How to close:** Check Goodfire GitHub/HF orgs and the post links.
- **Done when:** Yes/no with links.
- **Status:** closed
- **Findings:**
  - [S] No: no code, data, SAEs or lens weights linked; nothing Inkling-interp in goodfire-ai GitHub (only inference forks sglang-/vllm-/smg-/dynamo-goodfire) or the Goodfire HF org — https://github.com/goodfire-ai; https://huggingface.co/api/models?author=Goodfire.
  - Substitutes: transformers ≥5.24 + nnsight, NDIF Looped Lens Challenge (https://ndif.us/looped-lens-challenge/); community SAEs mm1m1/inkling-2-mini-saes (instruct, layers 3,8,11,14,17,21, 32k features) — https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/67.

### GAP-GF-03 (P1)
- **Question:** Which model (instruct vs base), which prompts, how many tokens, which truncation?
- **Why it matters:** Needed for a faithful reproduction.
- **Known now:** Plan says data truncation method unknown (D9).
- **How to close:** From post; else contact is user's call.
- **Done when:** Settings card.
- **Status:** partial
- **Findings:**
  - [S] Data FineWeb with counts above; lens metrics: final top-1 in lens top-50, and lens mass on final top-50 — Goodfire post.
  - [S] Checkpoint not named: Goodfire had "early access to the weights of Inkling 2 Mini" (post Nov 20 2026 = Instruct release day; Base Dec 11 2026) — https://thinkingmachines.ai/news/inkling-2-mini-base/. [E] most likely Instruct or a pre-release.
  - Still unknown: chat template vs raw text, truncation (~33 tokens/doc suggests heavy truncation [E]), BOS handling, lens read site, tuned-lens parametrisation, J-lens averaging set.

## G. Verification tooling

### GAP-VER-01 (P1)
- **Question:** Can Anneal be installed and produce a receipt on this Mac (or needs x86_64 Linux VM)?
- **Why it matters:** Decides Anneal scope.
- **Known now:** Alpha; plan says receipts from x86_64-linux VM [agent claim, unverified].
- **How to close:** Install, verify the README example, then one ix-kv function.
- **Done when:** Receipt or documented failure.
- **Status:** partial
- **Findings:**
  - [S] Anneal alpha supports only x86_64-unknown-linux-gnu on Linux glibc; ExecSeal sandbox Linux-only — https://github.com/google/anneal/blob/main/docs/alpha.md L11-30. Release toolchain archive linux-x86_64 only.
  - [S] aarch64-darwin build fails (missing -lz/-liconv), capture refuses aarch64-apple-darwin, Darwin realpath accepts "file/" — https://github.com/google/anneal/issues/988 (OPEN); native macOS PR https://github.com/google/anneal/pull/971 OPEN, unmerged. flake.nix declares aarch64-linux.
  - [M] lima/colima installed but not running; nix not installed. No receipt produced. Route: Linux VM.

### GAP-VER-02 (P1)
- **Question:** Which Rust subset does Anneal accept in practice (structs, slices, loops, indexing)?
- **Why it matters:** Whether host code must be shaped for it.
- **Known now:** Agent cites docs/alpha.md:210 "Profile v1 refuses fields, indexing, dereferencing" [unverified by me].
- **How to close:** Read docs; try examples.
- **Done when:** Supported-feature table.
- **Status:** closed
- **Findings:**
  - [S] Profile v1 (locked lean-miri correspondence): integers 8-128 bit/usize, bool, char, (), Ordering, (T,bool) overflow pairs, fieldless enums; direct monomorphic calls; refuses refs, pointers, slices, arrays, structs, floats, general tuples, generics, place projections, Aggregate rvalues; no normal deps — alpha.md L199-230.
  - [S] Profile v2 experimental (receipts carry "experimental Profile v2 MIR semantics"): slices, arrays, owned structs, single-level refs, raw pointers, Option/Result, Vec/Box via CoreCallOp, usize index projections.
  - [S] Capture refuses <usize as Ord>::min (#423), cmp::max on derived-Ord enums (#1017); inline spec lowering rejects NonZeroUsize/generics/Option/&self/tuples (#1120, enhancement); --extern breaks on transitive deps (#969); #892 2-variant enum tags only on nightlies newer than the 2026-05-31 pin — https://github.com/google/anneal/issues/.
  - Not checked by verifier: "no floats in v2".

### GAP-VER-03 (P1)
- **Question:** Do FloatLib, TorchLean, TensorLean, VeriTile exist as described, build on Lean v4.37.0, and what do they really prove?
- **Why it matters:** Proof plan reuses them.
- **Known now:** Search-summary only.
- **How to close:** Clone, build, read main theorems.
- **Done when:** Per-library report: builds?, key theorems, license.
- **Status:** partial
- **Findings:**
  - [S] lean-toolchain/licence: FloatLib v4.37.0 MIT, TorchLean v4.37.0 MIT (requires FloatLib @main, rev 1f57cff), TensorLean v4.34.1 Apache-2.0, VeriTile v4.29.0 MIT, Hesper v4.28.0 Apache-2.0, VerifiedGPU v4.25.0-rc2 MIT; FloatLib/TorchLean mathlib b19a33db — https://github.com/lean-dojo/FloatLib, /lean-dojo/TorchLean, /TensorLean/TensorLean, /VeriInfra-Lab/VeriTile, /Verilean/hesper, /bkase/verified-gpu.
  - [S] FloatLib native Half/BF16 arithmetic tested, not proved; TensorLean PTX-only, 72 bugs; TorchLean GPU runtime LibTorch CUDA/ROCm; VerifiedGPU race-free WGSL Blelloch scan. LePallas: paper only (arXiv 2612.14168), no repo.
  - Claimed, not confirmed: FloatLib cast_add_cast/cast_mul_cast bridge theorems (not in README); Hesper RoPE/RMSNorm WIP axioms.
  - Only FloatLib and TorchLean can be lake deps of lean/spec. Builds not attempted.

### GAP-VER-04 (P1)
- **Question:** Lean + Mathlib build time and disk on this Mac.
- **Why it matters:** Swarm parallelism of proof packets.
- **Known now:** Unknown.
- **How to close:** Install elan; build pinned Mathlib.
- **Done when:** Times [M].
- **Status:** open
- **Findings:**
  - [M] elan/lean/lake not installed; shallow clones: FloatLib 82M / 2353 .lean files, TorchLean 55M / 1568. Not built.

### GAP-VER-05 (P2)
- **Question:** Real difficulty of each spec/04 theorem.
- **Why it matters:** Prioritising proof packets.
- **Known now:** Estimated only.
- **How to close:** Attempt S1, A1 statement + proof sketch first.
- **Done when:** Difficulty grade per theorem from an attempt.
- **Status:** open
- **Findings:**
  - No proof attempted. [E] FloatLib float_decide could decide E2M1×E4M3 exactness by evaluation; TorchLean reduction-order combinators fit R1/R2.

### GAP-VER-06 (P2)
- **Question:** Alternatives for host proofs if Anneal fails: Verus, Kani, Aeneas/Charon→Lean, Creusot — maturity on macOS arm64.
- **Why it matters:** Fallback path.
- **Known now:** Agent comparison only.
- **How to close:** Install each minimally; run one example.
- **Done when:** Comparison table [M].
- **Status:** partial
- **Findings:**
  - [S] Verus 0.2026.12.20 ships arm64-macos (MIT); Kani 0.68.0 ships aarch64-apple-darwin (Apache-2.0); Creusot LGPL-2.1 (conflicts with MIT/Apache policy) — https://github.com/verus-lang/verus/releases; https://github.com/model-checking/kani/releases; https://github.com/creusot-rs/creusot.
  - Claimed, not confirmed: Aeneas/Charon macos-aarch64 nightlies and Lean v4.36.0 backend.
  - [S] Prior art: TxVerify (mlc-ai/tx-verify) proved a production Gluon/PTX attention decode kernel in Lean and found two mbarrier bugs in vLLM Inkling 2 SM100 decode — https://github.com/vllm-project/vllm/pull/70200. None installed here.

## H. Speculative decoding

### GAP-SPD-01 (P1)
- **Question:** Acceptance rate of n-gram / suffix drafting on Base for code, prose, long-doc continuation.
- **Why it matters:** Whether spec decode is worth building first.
- **Known now:** Unknown.
- **How to close:** Simulate offline on the CPU reference or a baseline port.
- **Done when:** α per workload [M].
- **Status:** partial
- **Findings:**
  - [S] No acceptance data on Base anywhere. n-gram beats EAGLE/EAGLE-3 on code editing (InstructCoder) and grows with length — https://arxiv.org/abs/2601.11580. SuffixDecoding weak on open-ended Spec-Bench, best on repetitive agentic traffic — https://arxiv.org/abs/2411.04975.
  - [S] rustling n-gram on instruct: 483/567 accepted on a code-copying reply (M1 Max) — https://github.com/onatm/rustling/blob/main/docs/internals.md. Claimed, not confirmed: "3 of 21 in an agent turn".
  - Still open: offline measurement on Base.

### GAP-SPD-02 (P2)
- **Question:** Acceptance of the instruct DSpark head on Base hidden states.
- **Why it matters:** Free drafter if it works.
- **Known now:** DSpark head ships with instruct only [M config]; window convention question open.
- **How to close:** Load head; run on Base features.
- **Done when:** α [M].
- **Status:** partial
- **Correction (verified):** Known-now correction: window convention partly answered — SGLang uses window under DSPARK and window−1 otherwise, and draft taps must end with sentinel 48; which convention matches training is open [S /private/tmp/claude-501/s/418748911588/scratchpad/sgl/inkling2.py:493-509].
- **Findings:**
  - [S] SGLang DSpark taps must be sorted, unique and end with sentinel num_visits=48 (post-final-norm); DSPARK mode uses sliding window = window, otherwise window−1 — /private/tmp/claude-501/s/418748911588/scratchpad/sgl/inkling2.py:493-509. Taps [5,23,41,48] — https://github.com/TandemLLM/TandemEngine/blob/main/docs/inkling-2-mini.md.
  - [S] Instruct DSpark head: mtp.safetensors, block_size 8, sample_from_anchor=false → 7 drafts — https://github.com/vllm-project/vllm/pull/69423; mean acceptance length 3.57-3.58 at k=7 GSM8K (#69028) [unverified].
  - Claimed, not confirmed (wrong): "~3.55 in #69081" (#69081 reports 3.44 GSM8K, 2.84 chat); "draft KV must stay bf16" (#70940 adds opt-in FP8 draft cache; bf16 is only the default).
  - [S] instruct-on-instruct: 39/42 accepted on code (unsloth #2), net negative when drafter memory pushes weights off-device (https://github.com/unslothai/unsloth/issues/21204).
  - Still open: acceptance on Base hidden states.

### GAP-SPD-03 (P2)
- **Question:** Acceptance of a 2-pass self-draft (Base trained for 3).
- **Why it matters:** Zero-weight drafter on the same model.
- **Known now:** Unknown; varloop twin got gsm8k 84.0% at 1 pass vs 88.5% at 3 [S mdx] (different checkpoint).
- **How to close:** Run 2-pass vs 3-pass top-1 agreement.
- **Done when:** α [M].
- **Status:** partial
- **Correction (verified):** Known-now addition: TML states fixed-pass only; Base is the end-of-healing checkpoint of a 3-pass-only lineage, so 2-pass is not a trained mode [S https://thinkingmachines.ai/news/inkling-2-mini/].
- **Findings:**
  - [S] TML: Inkling 2 Mini supports only a fixed number of passes; Base = checkpoint at end of healing → 2-pass Base is out of distribution — https://thinkingmachines.ai/news/inkling-2-mini/; https://thinkingmachines.ai/news/inkling-2-mini-base/.
  - [unverified] instruct post-hoc pass-2 exit: KL 0.8185, 68.3% top-1; gated p2_max≥0.99 qualifies 10.0% of tokens with 4.2% disagreement (KL 0.1752) — https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/98. Base cos_drift(p2→p3) 0.755-0.786 [unverified] — https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/discussions/3.
  - [S] varloop (different model) GPQA Diamond 84.2% at 3 passes vs 79.2% at 2 — https://github.com/TandemLLM/TandemEngine/blob/main/docs/inkling-2-mini.md. Loop-cutting papers need trained predictors; arXiv 2611.37142 used the varloop checkpoint.
  - Still open: Base 2-vs-3-pass agreement [M].

### GAP-SPD-04 (P1)
- **Question:** Real cost of verifying k tokens on MoE (expert union size).
- **Why it matters:** The speedup formula depends on it.
- **Known now:** Formula only.
- **How to close:** Measure expert union statistics from routing captures.
- **Done when:** E[|union|] per k [M].
- **Status:** partial
- **Findings:**
  - [S] MoE spec decode: unique experts in verify batch U predicts verify time (R² 0.787 on Qwen3-Coder-30B-A3B, 128 experts top-8), speedup plateau ~2.34x beyond draft budget 6 — https://arxiv.org/abs/2609.22156; static K can be up to 1.5x slower — https://arxiv.org/abs/2506.20675.
  - [unverified] rflx-infer: 8-token verify hits 38-52 distinct experts per visit; 53.5-56.2% expert reuse across passes of a physical layer — https://huggingface.co/blog/reflexivity/fast-inkling-2-mini-1m-context-on-metal-and-cuda. T4 port: DSpark k=1..3 token-identical but net slower (32.1/31.7/29.1 tok/s) — https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/78.
  - [S] DSpark on 2×RTX 5060 Ti: plain 44.88 t/s, n_max=2 52.43 at acceptance 0.469, n_max=3 47.74 at 0.357, prose −1.6/−2.3% — https://github.com/ggml-org/llama.cpp/issues/33040.
  - [S] goethe.sh 8/52/112 experts for 1/8/32 tokens equals 128(1−(15/16)^n) [E: likely computed, not measured]; rustling Apple GPU batch token costs 0.62-0.66 of a lone token. Claimed, not confirmed: 0.264 ms/expert.
  - Still open: Base routing captures.

## I. Private Apple APIs

### GAP-PRV-01 (P1)
- **Question:** Inventory of classes/symbols in AppleNeuralEngine, ANECompiler, Espresso, AGXGPURawCounter, IOGPU, IOReport.
- **Why it matters:** Starting point for every private experiment.
- **Known now:** Only the folder listing [M].
- **How to close:** Read-only class-dump / nm on the dyld shared cache extract.
- **Done when:** Inventory files.
- **Status:** closed
- **Correction (verified):** Known-now correction: there is no IOReport.framework; IOReport is /usr/lib/libIOReport.dylib [M dyld_info -exports /usr/lib/libIOReport.dylib].
- **Findings:**
  - [M] Read-only dyld_info/ObjC dump: AppleNeuralEngine 135 exports (31 ObjC classes), ANECompiler 139, ANEServices 324, Espresso 6577 (292 e5rt_*, incl. e5rt_buffer_object_create_from_mtlbuffer/_from_iosurface), AGXGPURawCounter 5, GPURawCounter 32, IOGPU 377; IOReport is /usr/lib/libIOReport.dylib (~64 C exports) — /private/tmp/claude-501/s/418748911588/scratchpad/prv/probe_out.txt; docs/research/notes/private-apis.md. Exact per-framework counts not recounted by the verifier.

### GAP-PRV-02 (P1)
- **Question:** Which IOReport channels exist on M4 Max / macOS 26.5.2 (GPU/CPU/ANE/DRAM energy, bandwidth) and which work without sudo?
- **Why it matters:** Joules/token and bandwidth monitoring.
- **Known now:** Tools (macmon, mactop, macpow) use it; some channels broke on newer macOS [search-summary].
- **How to close:** Enumerate channels; sample during a GPU load.
- **Done when:** Channel list with units and sudo needs [M].
- **Status:** partial
- **Findings:**
  - [M] IOReportCopyAllChannels: 10,674 channels unprivileged; Energy Model (AppleT6041PMGR, mJ) GPU, GPU SRAM, ANE, DRAM, DCS, AMCC, CPU, AGX "GPU Energy" (nJ) all update without sudo on 26.5.2; GPUPH, GPU_CLTM, throttler, CPU P-states, PMP DCS BW AMCC RD/WR histograms (32 bins, 32-1024 GB/s) — /private/tmp/claude-501/s/418748911588/scratchpad/prv/ioreport_channels.tsv, ioreport_sample_500ms.tsv.
  - [M] AMC Stats byte counters: subscription returns NULL unprivileged; merged subscription silently drops them.
  - [S] macOS 27: PMGR Energy Model needs com.apple.private.pmgr.nrg.reporting, root does not help — https://github.com/k06a/macpow/blob/HEAD/README.md L204-218; https://github.com/vladkens/macmon/blob/HEAD/readme.md L242-248.
  - Still open: root access to AMC; sampling under controlled load (machine was busy: GPU at P15, ~8.9 W).

### GAP-PRV-03 (P2)
- **Question:** AGXGPURawCounter / Metal counter sets: what per-kernel counters are readable?
- **Why it matters:** Occupancy, stall reasons, cache hit rates for tuning.
- **Known now:** Unknown.
- **How to close:** Public MTLCounterSet first; then private framework inventory.
- **Done when:** Counter list [M].
- **Status:** partial
- **Findings:**
  - [M] Public Metal counter set on M4 Max: timestamp only, stage-boundary sampling only. GRCCopyAllCounterSourceGroup fails ("Fail to instantiate AGXGPURawCounterSourceGroup") unentitled. Catalogue AGXMetalPerfCountersExternal.plist: 3905 SHA-256-hashed counter names in 41 partitions — /private/tmp/claude-501/s/418748911588/scratchpad/prv/probe_out.txt, grc_out.txt.
  - Per-kernel occupancy/stall/cache counters not obtainable in-process; Instruments is the only route found.

## J. Performance

### GAP-PERF-01 (P0)
- **Question:** Measured tok/s and TTFT of llama.cpp and MLX for Inkling-2-Mini(-Base) on this Mac over the length grid.
- **Why it matters:** The bar to beat; sanity check for our byte model.
- **Known now:** Not measured; community claims unverified.
- **How to close:** T-BENCH B2 packets.
- **Done when:** Grid report [M].
- **Status:** partial
- **Findings:**
  - [S] M4 Max 40c, mlx-lm PR #2086, official instruct weights: 39.28 tok/s at 4k, 36.06 at 16k, prefill 933/714 tok/s, peak 22.9-23.2 GB — https://github.com/ml-explore/mlx-lm/pull/2086 (tj-doomer).
  - [S] M5 Pro Base: NVFP4 experts + affine 4-bit dense 39.39 tok/s at 512 → 20.44 at 128K; official weights 31.77 at 512 — https://huggingface.co/pratikgx/Inkling-2-Mini-Base-MLX-4bit.
  - [S] Baseline trap: mainline llama.cpp Metal ran NVFP4 matmul on CPU (2 threads); fair baseline needs non-NVFP4 GGUF or a fixed build — https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/7, /discussions/19.
  - Not measured here.

### GAP-PERF-02 (P1)
- **Question:** Sustained vs burst performance on battery and AC, display on/off.
- **Why it matters:** Laptop reality.
- **Known now:** Unknown.
- **How to close:** P-THERM.
- **Done when:** Curves [M].
- **Status:** partial — AC 30 s sustained GPU 15.56 TFLOPS stable; 10 s all-three ~95 W rails with no throttling; TDP envelope sourced (120–144 W system) [M/S]; battery/unplugged and 10-min soak still open. See probes/results/CO-TDP.md.
- **Findings:**
  - [M] AC-only: clean 30 s sustained GPU half-MMA 15.56 TFLOPS stable (p10 15.55, p90 15.57); 10 s all-three burst ~95 W SoC rails, GPU 14.99 TFLOPS (−4.0%); no thermal throttling observed in these short runs — CO-TDP.md, TDP-*.txt.
  - [S] TDP context: M4 Max 16" CPU 50 W PL1 / 57 W PL2, GPU 75 W TDP, 140 W adapter; system ~144 W peak then ~120 W sustained; 14" throttles 10–20%; Low Power GPU ~33% / CPU ~80%; High Power fan strategy — notebookcheck, MacRumors, Eclectic Light (links in CO-TDP.md).
  - Still open: battery/unplugged and display-on 10-minute thermal soak; ANE 4-minute heat slowdown seen on M6 (30–45%) not yet measured on this M4 Max.
  - No reader covered this.

### GAP-PERF-03 (P0)
- **Question:** Is the byte model right? Dense bf16 2.72 GB + experts 1.84 GB + unembed 0.92 GB per token.
- **Why it matters:** Every speed estimate.
- **Known now:** From tensor headers by an agent [M-derived], not re-derived by me.
- **How to close:** Recompute from the safetensors header in ix-weights.
- **Done when:** Byte table regenerated [M].
- **Status:** partial
- **Findings:**
  - [S] lm_head BF16 matvec reads 926 MB (matches spec unembed 0.92 GB) — https://github.com/sgl-project/sglang/pull/52751. BF16-expanded experts 45.6 GiB (#53269) vs 49 GiB (#52902), not reconciled.
  - [S] Two Metal engines: MacInfer ~5.4 GB read per token (~2.6 GB bf16 attention over 48 visits + 1.84 GB experts) — https://github.com/macinfer/macinfer/blob/main/docs/adr/ADR-069-inkling-2-mini-decode-on-the-gpu.md, ADR-066; Strata 5.52 GB short / 5.99 GB at 10k — https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning.
  - Claimed, not confirmed: unsloth #7 "16.6 MiB per 1K tokens q8_0 = exactly refmath 32 KiB/token" (not located; 17,408 B × 1024 = 17.0 MiB). Confirmed: one NVFP4 w13 layer = 382.2 MB (4.4998 b/param, unsloth #29).
  - Still open: regenerate byte table from the header [M].

## K. Data, evals, licences

### GAP-DAT-01 (P0)
- **Question:** Which fixed corpus and prompt set for accuracy (perplexity, KL, top-1) on a Base model?
- **Why it matters:** Accuracy claims need a pinned dataset.
- **Known now:** Plan mentions FineWeb; not chosen.
- **How to close:** Pick, pin by hash, licence check.
- **Done when:** Dataset card.
- **Status:** partial
- **Findings:**
  - [S] Community refs are instruct-only: wikitext-2 PPL 7.653 for UD-Q8_K_XL vs 7.651 — https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/raw/main/Mainline_Support/README.md; implementation-to-implementation floor KLD ~5e-4 — https://github.com/unslothai/llama.cpp/pull/395; task evals could not tell 1-bit from 8-bit (McNemar p≥0.45) — https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/53. Use KLD/top-1.
  - [S] Base PPL 7.24 held-out under MLX [third-party] — https://huggingface.co/hizkifw/Inkling-2-Mini-Base-MLX-3bit-GPTQ. Corpus still to choose.

### GAP-DAT-02 (P1)
- **Question:** Capability evals suitable for a Base model (few-shot) to gate FAST modes.
- **Why it matters:** KL alone can hide capability loss.
- **Known now:** Not chosen.
- **How to close:** Select few-shot suites; run on baseline.
- **Done when:** Eval list + baseline numbers [M].
- **Status:** open
- **Findings:**
  - No reader covered this.

### GAP-DAT-03 (P2)
- **Question:** Licences: model (Apache-2.0 [S]), SGLang vendored code (Apache-2.0), any Lean libraries, datasets.
- **Why it matters:** Repo hygiene.
- **Known now:** Partly known.
- **How to close:** Check each.
- **Done when:** Licence table.
- **Status:** partial
- **Findings:**
  - [S] Licences confirmed: Anneal BSD-2-Clause OR Apache-2.0 OR MIT; TensorLean, Hesper Apache-2.0; VerifiedGPU, TorchLean, FloatLib, VeriTile MIT; Creusot LGPL-2.1 (excluded) — see GAP-VER-03/06. Remaining: vendored-code audit.

## L. Secondary sources

### GAP-SRC-01 (P3)
- **Question:** Inkling 2 Mini benchmark numbers (Artificial Analysis, MindStudio, llm-stats) conflict.
- **Why it matters:** Only context, not decisions.
- **Known now:** Aggregator numbers [search-summary].
- **How to close:** Read model card tables directly.
- **Done when:** Cited table.
- **Status:** closed
- **Findings:**
  - [S] TML publishes no benchmark suite for Base ("We do not publish a standalone benchmark suite for Inkling 2 Mini Base") — https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base. Only primary table is instruct (TML launch blog; SWE-bench Verified 79.2%) — https://thinkingmachines.ai/news/inkling-2-mini/. Aggregator numbers not needed for Base.

### GAP-SRC-02 (P2)
- **Question:** FlashAttention-4, FP4 attention, looped-KV papers, spec-decode studies: read only via summaries.
- **Why it matters:** Kernel and KV design ideas.
- **Known now:** Search-summary.
- **How to close:** Read each primary paper relevant to a packet before that packet starts.
- **Done when:** Notes per paper linked from the packet.
- **Status:** partial
- **Findings:**
  - [S] 20 papers opened (abstract + targeted sections): FA4 computes exp with a degree-3 polynomial on part of entries and rescales only when the running max grows by > log2(256)=8.0, so outputs are not bitwise equal to a naive softmax — https://arxiv.org/abs/2603.05451. Also DSpark 2607.05147, DFlash 2602.06036, P-EAGLE 2602.01469, SuffixDecoding 2411.04975, MoE-SD 2609.22156/2506.20675/2607.12696, LoopSeer 2612.10513, SRFT KV 2611.29092, one-loop 2611.37142 — docs/research/notes/papers-community.md.
  - Not linked from packets yet; FP4-FA4 Direct-P non-causal claim not checked.

## M. My own review

### GAP-REV-01 (P1)
- **Question:** The 98K-character agent plan (docs/research/PLAN_FINAL.md) not fully read by me.
- **Why it matters:** Claims in it may be wrong.
- **Known now:** Structure + key sections read.
- **How to close:** Full read; move verified claims into spec/, mark the rest.
- **Done when:** Every spec/ claim traceable to a verified source.
- **Status:** open
- **Findings:**
  - Out of scope for readers.

## N. Build infrastructure

### GAP-INF-01 (P1)
- **Question:** Does mbx (mr-boxington) work with this workspace layout and many worktrees on macOS?
- **Why it matters:** Swarm build speed.
- **Known now:** README read only.
- **How to close:** Install; build a 3-crate skeleton in 3 worktrees.
- **Done when:** Cache hit report [M].
- **Status:** open
- **Findings:**
  - Out of scope.

### GAP-INF-02 (P1)
- **Question:** Disk budget: weights 19.5 GB + repack + captures + Lean/Mathlib + per-worktree targets vs 325 GB free.
- **Why it matters:** Avoid filling the SSD mid-run.
- **Known now:** 325 GB free [M].
- **How to close:** Estimate per component; set quotas.
- **Done when:** Budget table.
- **Status:** partial
- **Findings:**
  - 297 GiB free; budget estimate leaves > 150 GB margin after weights, repack, 100 GB capture quota, Lean/Mathlib. [M probes/results/CLEAN.md, ixprobe clean runs]
  - Out of scope.

### GAP-INF-03 (P1)
- **Question:** How many agents can run at once on this Mac without starving GPU/memory leases?
- **Why it matters:** Swarm size.
- **Known now:** Workflow cap is 14 agents; machine limits unknown.
- **How to close:** Trial with 4, 8, 14 builders on wave-1 packets.
- **Done when:** Recommended swarm size [M].
- **Status:** partial
- **Findings:**
  - 29 agent-like processes use ≈ 4.5 GB RSS, ≈ 36 GB free memory at measurement time; GPU work must stay serialized by the ixprobe lease. [M probes/results/CLEAN.md, ixprobe clean runs]
  - Out of scope. [M] note: other agents keep the GPU at P15 (~8.9 W), so measurements need a quiet window.

## O. Community sources: issues, PRs, discussions (read in the 2026-12-21 backfill)

I had not looked at any GitHub issue, PR or Hugging Face discussion before this section. Titles are now indexed in
[docs/research/community-index.md](../docs/research/community-index.md); none were read when this section was written; they have now been read (notes in docs/research/notes/). Search limits: the vLLM PR search and SGLang PR search hit the 300 cap; llama.cpp did not (with --limit 300: 63-66 issues, 166 PRs) [S gh search issues/prs --repo ggml-org/llama.cpp --limit 300, re-run 2026-12-21]; community-index.md used limit 50/40, so its "50, hit limit" note is an artefact of that limit.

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
- **Status:** closed
- **Correction (verified):** Correction (#32778/#32710): not a length property. Both are a llama.cpp scheduler bug: op-offload of CPU-resident experts in loop layers 6-17 copied only experts needed by the first pass; trigger is a micro-batch ≥32 tokens, avoided with --no-op-offload or -ub 16; fixed by PR #32807; the "96 = 6×16" idea was speculation. Lesson for ix: corrupt KV/conv state persists through the prefix cache [S https://github.com/ggml-org/llama.cpp/issues/32710 ; /issues/32778 ; /pull/32807].
- **Correction (verified):** Correction (#33091 / #75376): llama.cpp #33091 — loader sizes markov_w1 from the target unpadded n_vocab while w2 uses n_vocab_draft, and the published drafter lacks markov_w2 entirely; vLLM #75376 is a runtime assert in the rejection sampler (#61152 replaced min with assert draft_vocab≤vocab; target logits 200058, DFlash2 draft 201024), not a loader failure. Base has no DSpark head (GAP-SPD-02 only) [S https://github.com/ggml-org/llama.cpp/issues/33091 ; https://github.com/vllm-project/vllm/issues/75376].
- **Correction (verified):** Correction (#70267): not a DSpark acceptance bug. Verify runs K+1=8 rows and Inkling 2 kernels pick tiles/reductions by row count; under VLLM_BATCH_INVARIANT=1 with #70471/#70529 DSpark matches no-spec bit for bit [unverified result]. Lossless in distribution, not in bits, by default [S https://github.com/vllm-project/vllm/issues/70267 (devanshi-code18 2026-12-05); /issues/70266].
- **Correction (verified):** Correction (#48150/#59142): #48150 is Marlin-runner specific (atomics + token order); #59142 is TP>2 NCCL, not applicable to one GPU. Transferable lesson: #54044 batch-size-dependent kernel selection breaks prefill/decode equality (KL 1.5e-4..5.8e-3 per gate) [S https://github.com/sgl-project/sglang/issues/48150 ; /issues/59142 ; /pull/54044].
- **Correction (verified):** Correction (#51102): not only Triton/HIP; production CUDA JIT epilogue inkling_gate_topk_renorm.cuh:167-185 also returns NaN; issue open 2026-12-21; #38320 stalled; linked fix #51182 closed unmerged [S https://github.com/sgl-project/sglang/issues/51102].
- **Correction (verified):** Correction (#51205): about Inkling 1 (modeling_inkling.py InklingShortConvolution), not Inkling2Loop. Inkling2 analogue: the PyTorch dynamic-conv path mixes packed sequences; only the hub kernel separates them; PR #51986 closed unmerged [S https://github.com/huggingface/transformers/issues/51205 ; /pull/51986].
- **Findings:**
  - All five engine families read and turned into trap cards: docs/research/traps.md (link, root cause, ix module, regression test, ladder impact, verified flag). Family notes: docs/research/notes/{llamacpp-issues,llamacpp-prs,vllm,sglang,transformers,unsloth-ggml,hf-discussions,mac-ports}.md.
  - [S] llama.cpp: 65 issues with comments, 46+85 PR bodies (count of 85 PRs not checked by verifier). Key: https://github.com/ggml-org/llama.cpp/pull/32704 (passes 2-3 lose NVFP4 scales, PPL 130.43 vs 7.6531), https://github.com/ggml-org/llama.cpp/issues/32910 (12×587 MiB staging kept alive), /issues/32744 (expert cache keyed per visit, +48-65% after fix), /issues/32718 (265 vs 17 splits), /issues/32710 + /issues/32778 (op-offload of looped experts, fixed by /pull/32807), /issues/31472 (repack gemm iff nrows>3).
  - [S] vLLM 74 threads: https://github.com/vllm-project/vllm/issues/70043 (conv same-launch race), /issues/70266 + /issues/70267 (row-count dependent kernels), /issues/74431 (int32 overflow), /issues/49049, /pull/62902, /issues/69199, /issues/75376, /pull/70200.
  - [S] SGLang 178 threads: https://github.com/sgl-project/sglang/issues/51102 (renorm NaN, CUDA JIT too), /issues/46572, /pull/55900, /pull/56693, /issues/60060, /issues/57881, /pull/58881, /pull/54027, /pull/53269, /issues/50583, /pull/56081.
  - [S] transformers 27 issues/PRs: https://github.com/huggingface/transformers/issues/50599, /issues/51195, /pull/51231, /pull/51657, /issues/51605, /pull/51161, /issues/51464.
  - mlx-lm only partly covered (PR #2086, #2093). Claimed, not confirmed: #23268 "near-tie replay loops forever" (it is a draft-loop timeout).

### GAP-COM-02 (P0)
- **Question:** Does Hugging Face transformers already ship an Inkling2Loop implementation (issues #51205, #51352, #51464 suggest yes), and does it load Base on CPU or MPS?
- **Why it matters:** A third independent reference implementation (GAP-MOD-08); MPS segfault reported (#51464).
- **Known now:** issue titles only.
- **How to close:** read transformers source + those issues; try a CPU load.
- **Done when:** yes/no + version + load result [M].
- **Status:** partial
- **Correction (verified):** Known-now correction: issues were read, not titles only: #51464 (MPS segfault, open, unverified), #51352 (training-only gradient-checkpoint memory), #51205 (Inkling 1) [S https://github.com/huggingface/transformers/issues/51464 ; /issues/51352].
- **Findings:**
  - [S] Yes, transformers ships Inkling2Loop since v5.24.0 (see GAP-MOD-08). Base config: model_type inkling2_loop, Inkling2LoopForConditionalGeneration, eos 199999, model_max_length 524288; Base vs Instruct config differ only in eos, model_max_length, mtp_config (both is_varloop:false) — https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/resolve/main/config.json.
  - [S] HF validation only requires loop_num_passes≥1 and never reads is_varloop, so Base can silently run at 1-2 passes — https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/models/inkling2_loop/modular_inkling2_loop.py#L117-L127.
  - [S] HF keeps router, sconv and controller gain/forget in fp32, MXFP8 scales as float8_e8m0fnu, dequantizes NVFP4 to bf16 (vLLM #73629; HF code). MPS: #51464 OPEN, 0 comments, segfault copying packed U8/F8 to MPS (transformers 5.24.0, torch 2.14.1) [unverified]; CPU load ~47 s on a 128 GB Mac [unverified]. Draft PR #51062 keeps experts packed on MPS (9.9 GiB, 29.6 tok/s M3 Max) [unverified].
  - [E] bf16-dequantized model (~46-50 GiB) exceeds the 51.84 GiB Metal working set margin; CPU bf16 on 64 GB is tight.
  - Still open: load result on this Mac [M].

### GAP-COM-03 (P0)
- **Question:** What have others already achieved on Macs?
- **Why it matters:** Our speed bar and ideas. Titles: HF Inkling-2-Mini #98 "Native Swift 6 & Apple Core AI ports for Mac (68.8 tok/s, untouched NVFP4/MXFP8)", #100 "MacInfer ... 24 GB Macs", unsloth GGUF #28 "M5 Max notes", unsloth #47 MacBook Air M4.
- **Known now:** titles only; my own estimate for exact bf16 was ~74 tok/s [E], so 68.8 tok/s [unverified] means the bar is already near our ceiling.
- **How to close:** read each; reproduce the best one on this Mac.
- **Done when:** measured tok/s of each reproducible port [M] + their techniques listed.
- **Status:** partial
- **Correction (verified):** Known-now correction: 68.8 tok/s is not plain exact decode: M3 Max, DFlash 2 tree speculation (separate 495M Q4 block-diffusion drafter; lossless part) with dense projections quantized BF16→Q8 g64 (KL 0.0027, lossy part). Not comparable to the ~74 tok/s exact bf16 ceiling [E]. Comparable plain-decode figures: 39.28 tok/s official weights M4 Max (MLX), 55.4 lossy pack M3 Max (Strata) [S https://github.com/alexpospekhov/inkling-2-mini-apple-silicon ARTICLE.md L29; https://huggingface.co/blog/alexpospekhov/inkling-2-mini-apple-silicon; https://github.com/ml-explore/mlx-lm/pull/2086].
- **Correction (verified):** Known-now correction: "unsloth #47" and "unsloth GGUF #28" are HF discussions on unsloth/Inkling-2-Mini-GGUF, not GitHub issues: #47 Ollama on M4 Air 16GB Q2_K_XL (16.2 tok/s), #28 mainline b12721 on M5 Max with DSpark [S https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/47 ; /discussions/28].
- **Findings:**
  - [S] Inkling Mac port detailed: alexpospekhov Pure Apple Core AI 68.8 tok/s (M3 Max, macOS 27.3b2) / 66.4 b3, 2.4–2.9 GB dirty RAM, 18.6 GB clean mmap; Swift 6+mlx-swift 65.7 tok/s lossless / 76.3 mean / 95.4 JSON, 768K sparse context 52.5 tok/s; Vision ViT on ANE 18.5 ms/crop (3.61× vs GPU); ANE drafter concurrent with GPU decode dropped GPU BW 13.4% and was dropped — huggingface.co/blog/alexpospekhov/inkling-2-mini-apple-silicon, docs/DECISION_LOG.md; co-exec/TDP synthesis in probes/results/CO-TDP.md.
  - [S] Best plain decode with official weights on M4 Max 40c: 39.28 tok/s at 4k, 36.06 at 16k (mlx-lm #2086). Strata on M3 Max own SQ-20 pack 40.8 → 55.4 tok/s after 36 patches, 925 → 651 barrier groups at ~5.6 us — https://github.com/chrispatil/inkling-2-mini-metal-kernel-tuning. MacInfer ~25 tok/s M5 Pro 24 GB, ~19 at 31K, official weights + SSD expert streaming — https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/100.
  - [unverified] rflx-infer M4 Max 64GB: 65.8 tok/s target-only on IQ4_NL (lossy), one command buffer + serial encoder, zero barriers (+37.8% over 47.7); 105.3 tok/s with DSpark (instruct); KV-bound past ~48K, plan switch at T=49,152; 40.8 at 128K, 12.0 at 1M — https://huggingface.co/blog/reflexivity/fast-inkling-2-mini-1m-context-on-metal-and-cuda. oMLX M4 Max 128GiB 59.8 prose — https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/65.
  - [S] llama.cpp Mac: M3 Max IQ4_NL pp512 497.84 / tg128 32.20 (35.52 with fixed gates, #33773); M3 Ultra tg ~32-33, pp512 ~726 (#32940, #32948); M5 Max UD-Q4_K_XL tg 50 / pp512 1052 (#33034); M4 Max 36GB UD-IQ3_XXS tg 24.4-26.6 on master (#32808); stock Metal at 32K tg 3.95 vs 29.2 with PR #32808 (indexed-bias FA); Unsloth fork M5 Max Q8_0 tg128 54.1 / pp512 1510 (https://github.com/unslothai/llama.cpp/pull/626).
  - [S] closest unified-memory analogue: Strix Halo gfx1151 bs=1 20.3 → 27.8 tok/s; NVFP4 expert GEMM 40.2% of step at 77.9 vs 175.8 GB/s plain matvec — https://github.com/sgl-project/sglang/pull/56630, /pull/52751.
  - Claimed, not confirmed (wrong): "No mainline M4 Max numbers exist in any thread" — #32808 has M4 Max 36GB on master. Not located: "42-45 tok/s at 64K patched", "M4 Max ~40 tok/s oq4e".
  - Still open: reproduce best ports here [M].

### GAP-COM-04 (P0)
- **Question:** What has the community found about the loop itself?
- **Why it matters:** Directly about Base and our search space. Titles: HF Base #3 "28-arm study on Base & varloop: sparse pass KV masking, 1.53× adaptive looping, controller-frozen post-training"; HF Inkling-2-Mini #108 "fixed loop gates (no training, +12.5% decode)"; #99 "memory-hierarchy spread ... six hidden architecture traps"; #93 "4.27× prefill speedup"; llama.cpp #32768 cross-pass KV sharing, #34081 generic loop mechanism, #32785 / #32718 per-pass KV placement.
- **Known now:** titles only.
- **How to close:** read all; classify each claim by our ladder level (exact vs lossy) and verify the exact ones.
- **Done when:** claims table with ladder level and our verification status.
- **Status:** partial
- **Correction (verified):** Known-now correction: Base #3 findings 1-4 were measured on TML-d24-varloop-research (is_varloop=true), not Base; Base must run exactly 3 passes; only finding 5 (cos_drift 0.755-0.786) concerns Base, all L4 and unverified [S https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/discussions/3].
- **Correction (verified):** Known-now correction: #108 fixed gates is an L4 model change (WikiText-2 loss 2.576→2.599) on Instruct IQ4_NL; the speedup reflects llama.cpp gate-kernel overhead; not admissible in exact mode, at most a FAST knob [S https://huggingface.co/Max-ng/Prime-Inkling-2-Mini-GGUF].
- **Findings:**
  - Claims table (ladder level / status):
    - Per-pass KV/conv placement with physical layer (llama.cpp #32718/#33058/#34412): exact, byte-identical greedy [S] — adopt.
    - Cross-pass KV sharing (llama.cpp #32768, 8→4 global streams; vLLM loop_share_cache 13x chunk-size drift, max 5.53 nats, #71086; HF #51161 last_loop sharing "identical" on 128 greedy tokens [unverified]): lossy, never exact [S].
    - Fixed loop gates (llama.cpp #33773 open; HF Mini #108 / https://huggingface.co/Max-ng/Prime-Inkling-2-Mini-GGUF): L4 model change, WikiText 2.576→2.599 nats, gate weights 108→1.69 MiB, M3 Max +10%; controllers are ~56.6M MAC/token, ~1% active compute [E] [S].
    - Post-hoc pass-3 early exit (#98): KL 0.82-0.96 [unverified]; lossy.
    - Base #3 study: findings 1-4 are on TML-d24-varloop, not Base; only cos_drift(p2→p3) 0.755-0.786 is Base [unverified] — https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/discussions/3.
    - #93 SculptAttention: author says exact retrieval/ppl not validated; unknown.
    - #59 23M repro: block-bank ablation ppl 38.9→381, gate ablation 38.9→56.4 [unverified].
    - Varloop per-request loops 1..5 GSM8K 0.860/0.893/0.920/0.930/0.920, mixed batch bitwise under BI on an A100 branch only (vLLM #70924, closed) [S]; varloop gsm8k 87.4% vs fixed 94.0% (SGLang #51926) [S]. Loop flags only for varloop checkpoints (#51926, #53676).
    - Expert cache keyed by physical layer (unsloth fork #410): 541.9→247.3 MiB/token host→GPU, decode 9.63→15.31 [S]; one message mix per pass for all core layers (#403); depth-mix fusion bit-identical (#414).
    - Controller chain ~16% of b1 decode (824→447 us fused) on Inkling-2-Small W=4608, not Mini (SGLang #56012) [S].
  - [S] L0 semantics verified against SGLang: pass restart from prelude snapshot (inkling2.py:372-373), bank slice [len(prelude_blocks)+1:] + partial (inkling2.py:370), controller blend on bf16 RMS-normed inputs.
  - Still open: verify the exact-level claims on our own engine.

### GAP-COM-05 (P1)
- **Question:** Anneal's open defects that affect us.
- **Why it matters:** #988 aarch64-darwin build fails (macOS realpath), #1120 inline spec lowering rejects Option/generics/tuples, #987 Profile v1 stepper faults on compiler asserts, #986 deserialisation failures.
- **Known now:** titles only.
- **How to close:** read; reproduce on this Mac during GAP-VER-01.
- **Done when:** list of blockers for our use.
- **Status:** closed
- **Correction (verified):** Known-now correction: #1120 is labelled enhancement, not defect; it also rejects NonZeroUsize, &self, &usize params, closures, tuple let, enum patterns, prefix *; workaround: write specs out of line in Lean [S https://github.com/google/anneal/issues/1120].
- **Findings:**
  - [S] Blockers: no native Mac (#988 OPEN; PR #971 OPEN unmerged) → Linux VM. Shape constraints: #423, #1017 (min/max refused → explicit ifs); #892 (2-variant enums/Result refused on nightlies newer than pin); #969 (verified code in a dependency-free crate); #967, #1015 (workspace [profile]/[lints] or user [build] table refuse --manifest-path → use request.json); #1023 (no string parsing); #1086 (import bundled Anneal.BitVec, not Init BitVec). #987/#986 affect only the untrusted anneal-mir-eval probe. #1016: release tag exocrate pin zeroed → install from crates.io. #990: avoid Btrfs VM disk — https://github.com/google/anneal/issues/.

### GAP-COM-06 (P1)
- **Question:** Other sources never checked at all: Thinking Machines blog / tech report / model card in full, Tinker docs and cookbook, HF Spaces using the model (e.g. Synkling-2-Mini-Report, Post-Training-Inkling-on-Cyber-Data), arXiv papers on Inkling, Reddit / Hacker News / X threads, Goodfire GitHub/HF orgs, mlx-lm PR #2086 discussion, unsloth #20 "1.9× faster inference".
- **Why it matters:** Primary architecture details and prior results may be there.
- **Known now:** nothing.
- **How to close:** one reading packet per source family.
- **Done when:** each source family has a notes file with links.
- **Status:** partial
- **Correction (verified):** Known-now correction: unsloth #20 "1.9×" is Unsloth's llama.cpp fork vs mainline decode on NVIDIA/AMD, not a Mac result or model property; independent users saw 1.2-1.3× (per-GPU breakdown B200 1.63× / gfx1151 1.87× not verified) [S https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/20].
- **Findings:**
  - Notes files exist for every family: docs/research/notes/{tml-primary,papers-community,hf-discussions,unsloth-ggml,mac-ports,...}.md.
  - [S] TML primary: Base/Instruct/varloop model cards, Mini and Base news posts, 4-bit training blog, tinker-cookbook @b5432cbd, HF blog, nnsight blog, NDIF challenge; no TML technical report found (not independently confirmed).
  - [S] HN main thread (298 comments), ~16 X posts, rustling (README perf on M4 Max 40c 64GB; internals.md timings are M1 Max), TandemEngine, goethe, runtimenotes, cfc87.
  - [S] Unsloth "1.9x": fork-vs-mainline decode on NVIDIA/AMD; RTX 4080 users see 1.2-1.3x — https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/20.
  - Claimed, not confirmed: hf-discussions "all 189 threads read".
  - Not read: Reddit (blocked), HF Spaces (Synkling-2-Mini-Report etc.), Tinker docs subpages.

## P. New gaps from the 2026-12-21 backfill

Deduplicated across reader families. Source family notes: docs/research/notes/<family>.md.

### GAP-NEW-01 (P0)
- **Question:** How fast and how correct is llama.cpp on Base on this M4 Max: mainline vs Unsloth fork b13171+ vs mainline+PR #32808, FA on/off, depth 0..128K, native-NVFP4 vs non-NVFP4 GGUF, and what PPL vs SGLang?
- **Why it matters:** B2 baseline. Stock Metal runs biased attention / NVFP4 experts on CPU (98 splits, 2-10× slower), so an unfixed baseline inflates our speedups; Base never run in any llama.cpp thread.
- **Known now:** see source family notes.
- **How to close:** Quiet machine only. Convert Base with --outtype auto (or use bartowski / jan1k GGUF), build both trees, llama-bench -d 0,8192,32768,65536,131072 -fa 0/1, check GGML_SCHED_DEBUG splits = 2 and no CPU_Mapped experts, llama-perplexity on the GAP-DAT-01 corpus.
- **Source:** llamacpp-issues, llamacpp-prs, unsloth-ggml, hf-discussions, papers-community; https://github.com/ggml-org/llama.cpp/pull/32808 ; https://github.com/unslothai/llama.cpp/pull/626
- **Status:** open

### GAP-NEW-02 (P0)
- **Question:** Is B=1 decode on M4 Max launch/latency-bound rather than bandwidth-bound?
- **Why it matters:** llama.cpp CPU: 16.5 GB vs 8.95 GB quants decode at the same 13.1 t/s (#33091); Vulkan uses 25% of bandwidth with ~576 small MUL_MAT_ID dispatches (#33270); MacInfer idled 14 of 40 ms between 49 command buffers. The byte model (GAP-PERF-03) may not predict tok/s.
- **Known now:** see source family notes.
- **How to close:** Time a decode step vs a bandwidth-only replay of the same bytes; count dispatches and barrier groups per token.
- **Source:** llamacpp-issues, mac-ports; https://github.com/ggml-org/llama.cpp/issues/33091
- **Status:** open

### GAP-NEW-03 (P0)
- **Question:** Are all our Metal kernels (GEMV/GEMM, attention split, attn_res, conv, router) bitwise row-invariant across M=1..64, verify widths K+1 and position offsets, and what does the invariant variant cost?
- **Why it matters:** vLLM default kernels break bit equality for DSpark (#70267) and prefix hits (#70266); BI cost 1.1-2.9× step time (#70529); llama.cpp KLD 0.0034 between 1 and 4 sequences from routing near-ties (unsloth fork #403). R2 and F-PREFIX depend on it.
- **Known now:** see source family notes.
- **How to close:** Randomized row-invariance test per kernel variant on Metal; log router margins (score8−score9) over 100K Base tokens and count 1-ulp flips.
- **Source:** vllm, unsloth-ggml; https://github.com/vllm-project/vllm/issues/70266
- **Status:** open

### GAP-NEW-04 (P0)
- **Question:** Which expert numerics is "the model" for the C-mode ladder: W4A4/W8A8 activation fake-quant (training, hf_quant_config, SGLang native) or dequantized bf16 activations (HF, HF goldens, vLLM Hopper)? How large is the KL/top-1 band between them on Base?
- **Why it matters:** TML says training quantized activations; HF and HF goldens use bf16 activations; vLLM differs per GPU arch. Lens/decomposition results may differ between the two.
- **Known now:** see source family notes.
- **How to close:** Implement both modes in ix-ref; per-token KL, top-1, max logit diff on a fixed Base corpus [M].
- **Source:** transformers, vllm, tml-primary, papers-community; https://thinkingmachines.ai/blog/end-to-end-4-bit-training/
- **Status:** open

### GAP-NEW-05 (P0)
- **Question:** What exactly is scale_selection_rule fouroversix_mae, and is SGLang/vLLM's implementation (per-token amax/1536, 6.0 vs 4.0 e4m3 scale by smaller abs error, tie keeps 6) exactly TML's training-time Four Over Six?
- **Why it matters:** Bit-exact C-mode needs the exact activation scale choice.
- **Known now:** see source family notes.
- **How to close:** Read Four Over Six paper (arXiv 2512.02010), SGLang routed_quant.cuh (RQ:40-82), vLLM ops/nvfp4.py; CPU twin compared on random rows.
- **Source:** hf-discussions, tml-primary, vllm
- **Status:** open

### GAP-NEW-06 (P0)
- **Question:** Do Metal serial compute encoders on M4 Max need memory barriers between dependent dispatches when hazard tracking is on (rflx-infer claims zero barriers, +37.8%)?
- **Why it matters:** Sets the barrier count of the ix-metal decode plan (GAP-GPU-05); Metal 4 resources are untracked, so the claim may not transfer.
- **Known now:** see source family notes.
- **How to close:** Dependent dispatch chains with/without memoryBarrier, tracked vs untracked, bitwise output comparison + timing, under Metal validation.
- **Source:** hf-discussions; https://huggingface.co/blog/reflexivity/fast-inkling-2-mini-1m-context-on-metal-and-cuda
- **Status:** open

### GAP-NEW-07 (P0)
- **Question:** Is fp32 add/mul/fma on the M4 GPU round-to-nearest-even (MSL also allows RTZ), and the same for half/bf16 conversions?
- **Why it matters:** cspec and L1 assume RNE; the spec does not promise it.
- **Known now:** see source family notes.
- **How to close:** Exhaustive tie-case kernels vs CPU RNE reference; record in machine.json.
- **Source:** gpu-cpu-hw; MSL v4.1 §8.2
- **Status:** open

### GAP-NEW-08 (P0)
- **Question:** Can a 19.5 GB newBufferWithBytesNoCopy over the mmapped safetensors be created (maxBufferLength 38.88 GiB), and how does it count against recommendedMaxWorkingSetSize (51.84 GiB) and residency sets?
- **Why it matters:** Weights + 16 GiB KV at 512K + captures sit close to the working-set budget.
- **Known now:** see source family notes.
- **How to close:** Allocation probe on a sparse 20 GB file in the scratchpad; check currentAllocatedSize and failure modes. No weights download.
- **Source:** gpu-cpu-hw
- **Status:** open

### GAP-NEW-09 (P0)
- **Question:** Does our decoder's reading of the safetensors NVFP4 bytes match an independent decode bitwise (and is the GGUF NVFP4 block layout different)?
- **Why it matters:** Converters repack (ggml: low nibble j, high j+8 per 16-element sub-block). Our decoder must match safetensors bytes, not GGUF bytes.
- **Known now:** see source family notes.
- **How to close:** Decode one expert row via ix-weights and via HF Inkling2LoopDequantizeExperts / ggml dequant of a Base GGUF; bitwise compare.
- **Source:** unsloth-ggml, llamacpp-prs
- **Status:** open

### GAP-NEW-10 (P0)
- **Question:** What is the ANE weight-read (DRAM) bandwidth on M4 Max (base M4 ~67 GB/s)?
- **Why it matters:** Sets ANE prefill/drafter roofline; ANE DMA may not scale with the wider bus.
- **Known now:** see source family notes.
- **How to close:** Chain of 1x1 convs 2048 ch × 32 px, distinct weights per layer (751K §7.5 method); fp16 and 4-bit palettized.
- **Source:** ane
- **Status:** open

### GAP-NEW-11 (P1)
- **Question:** What error band does each external engine (MLX PR #2086, llama.cpp native-NVFP4 GGUF, HF transformers) have vs ix-ref on Base, and what are their known noise floors (TF32 depth mix, clip epsilon, ubatch KLD 0.0015-0.004, MLX half attention 497/505 top-1)?
- **Why it matters:** They are the only references runnable before SGLang dumps; none is bitwise.
- **Known now:** see source family notes.
- **How to close:** Dump logits / per-visit hidden states for 5-10 prompts from each; compare with ix-ref fp64; check MLX Base PPL vs hizkifw 7.24. Run llama.cpp with GGML_CUDA_DISABLE_FUSION / CPU at fixed ub.
- **Source:** mac-ports, llamacpp-prs, llamacpp-issues
- **Status:** open

### GAP-NEW-12 (P1)
- **Question:** Exact per-element formula and op order of the SiTU expert activation (llama.cpp "situ", 9 ops) vs refmath and SGLang.
- **Why it matters:** Experts kernel needs the bitwise op order (sigmoid of UNCAPPED gate × capped gate × capped up).
- **Known now:** see source family notes.
- **How to close:** Read llama.cpp src/models/inkling2.cpp + ggml-cuda situ kernel at a pinned commit and SGLang inkling2_moe.py:79-89.
- **Source:** llamacpp-issues
- **Status:** open

### GAP-NEW-13 (P1)
- **Question:** Relative-position bias index: bins for empty/future cells, positions ≥ 2^24, and is the bias identically zero beyond distance 1024 on global layers?
- **Why it matters:** #34891 index exact only below 2^24 (F32); 1M target needs integer math; zero-beyond-1024 would split global attention exactly into biased near window + bias-free far prefix.
- **Known now:** see source family notes.
- **How to close:** Read llama.cpp #34891/#32429 and SGLang inkling2_attn.py rel_extent; ix-ref test at bins 0, 1023, 1024, 2^24.
- **Source:** llamacpp-issues, papers-community
- **Status:** open

### GAP-NEW-14 (P1)
- **Question:** Are NVFP4 per-expert outer scales (amax/2688, ~4e-5..2e-4) and MXFP8 E8M0 exponents within ranges where fp16/bf16 intermediates lose precision or overflow?
- **Why it matters:** Hexagon saw 6.6% RMS error from fp16 subnormals (#33604); Triton upcast of E8M0 in fp16 under/overflows (#12226). Kernel must apply outer scale in an f32 epilogue.
- **Known now:** see source family notes.
- **How to close:** Scan all amax/denominator and MXFP8 scales from the header + tensors; check representability.
- **Source:** llamacpp-prs, verification
- **Status:** open

### GAP-NEW-15 (P1)
- **Question:** Can TxVerify (mlc-ai/tx-verify), AIRLean, or VerifiedGPU graded-effect typing be adapted to Metal / our tile DSL for barrier/race proofs?
- **Why it matters:** TxVerify found two real mbarrier bugs in Inkling 2 decode (#70200); no source covers Metal race freedom, which R2 assumes.
- **Known now:** see source family notes.
- **How to close:** Read repos and blog https://blog.mlc.ai/2026/11/24/what-must-we-trust-verifying-production-gpu-kernels-with-a-core-assumption-split; prototype on one tile-DSL kernel.
- **Source:** vllm, verification
- **Status:** open

### GAP-NEW-16 (P1)
- **Question:** Exact conv-state row layout per visit (4 streams; K/V per KV head, attn/mlp full width) and origin of vLLM's 832-wide padded head?
- **Why it matters:** Feeds ix-kv sizing, SSD snapshots, interp site ids.
- **Known now:** see source family notes.
- **How to close:** Read vLLM sconv_swa_attn.py InklingConvState and SGLang inkling2_sconv.py.
- **Source:** vllm
- **Status:** open

### GAP-NEW-17 (P2)
- **Question:** Enumerate vLLM Inkling PRs beyond the 300-hit search cap.
- **Why it matters:** PR list incomplete (search capped, follow-ups hit 403).
- **Known now:** see source family notes.
- **How to close:** gh search prs with in:title, paginated by created date.
- **Source:** vllm
- **Status:** open

### GAP-NEW-18 (P1)
- **Question:** Does SGLang main use a stable log-domain router normalization in every Inkling-2 path?
- **Why it matters:** #51102 open, #38320 stalled, #51182 closed unmerged: SGLang golden vectors may carry NaN on underflow rows; cspec must pick the log-domain form (refmath L25).
- **Known now:** see source family notes.
- **How to close:** Read current inkling_gate_topk_renorm.cuh and inkling2_route.py epilogues.
- **Source:** sglang
- **Status:** open

### GAP-NEW-19 (P1)
- **Question:** What are the 8600 output columns of the fused kvqr projection, and is [T,8600] ever materialized for a whole prefill chunk?
- **Why it matters:** Sets the int32 overflow threshold (~249.7K tokens) and per-visit bytes.
- **Known now:** see source family notes.
- **How to close:** Read inkling2_attn.py _project_sources and tensor shapes.
- **Source:** sglang
- **Status:** open

### GAP-NEW-20 (P2)
- **Question:** Where do padding/stale rows first become non-finite under graph replay; can a real-token path produce inf−inf in router partials?
- **Why it matters:** If real tokens can, cspec must define it.
- **Known now:** see source family notes.
- **How to close:** Read #55900/#55901 follow-ups; fuzz C-mode reference and record first non-finite op.
- **Source:** sglang
- **Status:** open

### GAP-NEW-21 (P2)
- **Question:** SGLang noise floor with --enable-deterministic-inference (same build twice, teacher-forced KL).
- **Why it matters:** Without it every L4 comparison vs SGLang is confounded (0.015-0.175 mean logprob noise).
- **Known now:** see source family notes.
- **How to close:** If B3 runs: two deterministic starts, pinned corpus.
- **Source:** sglang, llamacpp-issues
- **Status:** open

### GAP-NEW-22 (P3)
- **Question:** Exact NVFP4/MXFP8 expert byte count and BF16-expanded size (45.6 GiB in #53269 vs 49 GiB in #52902).
- **Why it matters:** Byte model and dequantized-exact memory plan.
- **Known now:** see source family notes.
- **How to close:** Compute from safetensors header shapes in ix-weights.
- **Source:** sglang
- **Status:** open

### GAP-NEW-23 (P1)
- **Question:** Does transformers ≥5.24 (5.27.1) load Base on this 64 GB Mac on CPU (bf16 or fp32), and can it dump per-visit hidden states as a graph oracle?
- **Why it matters:** Only independently written full reference runnable locally; ~46-50 GiB dequantized footprint is close to RAM.
- **Known now:** see source family notes.
- **How to close:** When weights allowed and machine quiet: uv venv, device_map=cpu, output_hidden_states on 32 tokens; record peak RSS, load time [M].
- **Source:** transformers, unsloth-ggml, tml-primary
- **Status:** open

### GAP-NEW-24 (P1)
- **Question:** How does the metal-moe-decode hub kernel (draft PR #51062) do NVFP4/MXFP8 gathered matvec on Apple GPUs, and does 29.6 tok/s (M3 Max) reproduce here?
- **Why it matters:** Direct prior-art Metal design; also check its stale softcap attributes.
- **Known now:** see source family notes.
- **How to close:** Fetch kernels-community/metal-moe-decode source read-only; read gate_up_act/down_sum.
- **Source:** transformers
- **Status:** open

### GAP-NEW-25 (P2)
- **Question:** Do HF bf16 lm_head logits and bf16 attention probabilities flip greedy tokens or change lens readouts on Base?
- **Why it matters:** Decides whether HF dumps are usable for lens cross-checks.
- **Known now:** see source family notes.
- **How to close:** Emulate HF rounding points in ix-ref; greedy flips and lens KL.
- **Source:** transformers
- **Status:** open

### GAP-NEW-26 (P1)
- **Question:** Does Metal 4 matmul2d on M4 Max give real speedup for the MXFP8 tail and bf16 prefill attention (MacInfer measured only on M5 Pro)?
- **Why it matters:** matmul2d accepts only ue8m0/32 scales, so NVFP4 needs half staging.
- **Known now:** see source family notes.
- **How to close:** Read MPPTensorOpsMatMul2d.h; microbench vs simdgroup_matrix (links GAP-GPU-04).
- **Source:** mac-ports
- **Status:** open

### GAP-NEW-27 (P2)
- **Question:** What causes llama.cpp's ~146 KB/token wired KV on Inkling (unbounded SWA visits? 4-slot pool?)
- **Why it matters:** ix-kv trap and B2 memory comparison.
- **Known now:** see source family notes.
- **How to close:** Read llama-kv-cache-iswa and inkling2* allocation; #32785, #32718.
- **Source:** mac-ports
- **Status:** open

### GAP-NEW-28 (P3)
- **Question:** Do MLX Metal qmm/gather_qmm kernels round the NVFP4 global factor to bf16 like (claimed) its fallback?
- **Why it matters:** How far MLX is from exact on experts.
- **Known now:** see source family notes.
- **How to close:** Read mlx/backend/metal/kernels/fp_quantized.h.
- **Source:** mac-ports
- **Status:** open

### GAP-NEW-29 (P1)
- **Question:** Plain autoregressive tok/s of the fastest exact/near-exact Metal engines (alexpospekhov SwiftRuntime without DFlash, MacInfer resident, rustling) on this M4 Max.
- **Why it matters:** The realistic bar; published numbers mix spec decode, SSD streaming or lossy packs. rustling README reports llama.cpp ~36 tok/s decode on M4 Max 40c [unverified].
- **Known now:** see source family notes.
- **How to close:** Read EXPERIMENT_LOG / MacInfer discussion #14; rerun protocols when machine is free.
- **Source:** mac-ports, papers-community
- **Status:** open

### GAP-NEW-30 (P1)
- **Question:** Was the training-time KV cache MXFP8 (Reddit claim), so that bf16 KV is not the training numerics?
- **Why it matters:** Decides the KV numerics of the C-mode anchor.
- **Known now:** see source family notes.
- **How to close:** Read TML 4-bit article sections on KV; SGLang MXFP8 KV option defaults.
- **Source:** hf-discussions
- **Status:** open

### GAP-NEW-31 (P1)
- **Question:** What is Base's maximum supported context (text_config has no max_position_embeddings; card says 512K; instruct claims 1M)?
- **Why it matters:** F-LONG, KV budget, planner grid and tau log-scaling tests need a bound.
- **Known now:** see source family notes.
- **How to close:** Diff Base/Instruct config fields, model cards, SGLang context defaults.
- **Source:** hf-discussions, papers-community
- **Status:** open

### GAP-NEW-32 (P2)
- **Question:** Does Base show cos_drift(p2→p3) ≈ 0.76 (Base #3), per layer and token?
- **Why it matters:** Core interp quantity; bounds 2-pass drafting and pass-2 logit lens.
- **Known now:** see source family notes.
- **How to close:** Log per-visit hidden states in ix-ref; cosine between pass outputs at visits 17/29/41.
- **Source:** hf-discussions
- **Status:** open

### GAP-NEW-33 (P1)
- **Question:** Real expert-union size U(k) and cross-pass expert reuse on Base (claims 38-52 experts per 8 tokens, 53-56% reuse; community 8/52/112 equals the uniform formula).
- **Why it matters:** Verify cost of spec decode; whether expert tiles stay cache-resident across a layer's 3 passes.
- **Known now:** see source family notes.
- **How to close:** Log top-8 ids per (visit, token) in ix-ref on code/prose/long docs; compare with 128(1−(15/16)^n).
- **Source:** hf-discussions, papers-community
- **Status:** open

### GAP-NEW-34 (P1)
- **Question:** Do third-party Base GGUFs (bartowski, AtomicChat, jan1k NVFP4, lyraaaa) keep NVFP4 experts and per-expert .scale tensors with inkling2_loop layout (block_count 24)?
- **Why it matters:** Only ready-made Base baselines; a file missing scales loads fine and gives PPL ~130.
- **Known now:** see source family notes.
- **How to close:** HTTP range-fetch GGUF headers only; list tensor types, .scale tensors, general.architecture, block_count, build.
- **Source:** unsloth-ggml
- **Status:** open

### GAP-NEW-35 (P1)
- **Question:** Does full Anneal verify work in an aarch64-linux lima VM via Nix .#omnibus-archive capturing for x86_64-unknown-linux-gnu, or is x86_64 emulation with the released archive needed?
- **Why it matters:** Decides cost/speed of every Anneal receipt.
- **Known now:** see source family notes.
- **How to close:** lima VM on ext4, install Nix, nix build .#omnibus-archive, cargo anneal verify on the scalar example; fallback cargo install cargo-anneal@0.2.0-alpha.19 under x86_64 emulation.
- **Source:** verification
- **Status:** open

### GAP-NEW-36 (P1)
- **Question:** Can our Anneal targets (block tables, rings, nibble unpack) stay in Profile v1 by passing scalar indices instead of slices?
- **Why it matters:** Only v1 receipts have the locked correspondence.
- **Known now:** see source family notes.
- **How to close:** Write pure-integer APIs (ring_slot(pos,cap), unpack_nibble(word,i)); capture; check mir_profile_version.
- **Source:** verification
- **Status:** open

### GAP-NEW-37 (P2)
- **Question:** Do FloatLib NVFP4/MX block-dot theorems (Numerics/Quantization/Block/{Dot,Working}.lean) already prove spec/04 Q1?
- **Why it matters:** Could replace a hand proof with an import.
- **Known now:** see source family notes.
- **How to close:** Read those files and THEOREMS.md; float_decide over 16 × finite E4M3 products.
- **Source:** verification
- **Status:** open

### GAP-NEW-38 (P1)
- **Question:** Which state does each Goodfire lens read (running sum, sublayer input x', mixed final_input), how is the tuned lens parametrised, what does the J-lens average over?
- **Why it matters:** Fig 9 cannot be reproduced faithfully otherwise; nnsight shows the site changes agreement drastically.
- **Known now:** see source family notes.
- **How to close:** Ask Goodfire (user's call); implement all three site variants and match Fig 9 on Instruct.
- **Source:** tml-primary
- **Status:** open

### GAP-NEW-39 (P1)
- **Question:** Are the d2027 outlier and the B3-dominant cross-loop reading present in Base, or created by post-training?
- **Why it matters:** Goodfire analysed Instruct/pre-release; a Base-vs-Instruct difference would be a headline result.
- **Known now:** see source family notes.
- **How to close:** Compute Fig 7/Fig 8 statistics on Base and Instruct with the same FineWeb sample.
- **Source:** tml-primary
- **Status:** open

### GAP-NEW-40 (P2)
- **Question:** Where did varloop branch from the Base lineage, and how much do Base, Instruct and varloop weights share?
- **Why it matters:** Comparability of controllers; transferability of the instruct DSpark head.
- **Known now:** see source family notes.
- **How to close:** Weight diffs from headers + sampled tensors; lineage only TML can answer.
- **Source:** tml-primary
- **Status:** open

### GAP-NEW-41 (P2)
- **Question:** What lens designs won the NDIF Looped Lens Challenge?
- **Why it matters:** Free validated baselines for ix-interp.
- **Known now:** see source family notes.
- **How to close:** Read ndif-team/looped-lens-challenge repo, leaderboard, winners (MIT).
- **Source:** tml-primary
- **Status:** open

### GAP-NEW-42 (P1)
- **Question:** Is the M4 Max ANE accumulator Q15.16 with half-away rounding (751K, base M4) or fp32-class RNE (Bryngelson, M1)?
- **Why it matters:** Exact ANE emulator in ix-numerics and the 32768 overflow guard.
- **Known now:** see source family notes.
- **How to close:** Port 751K numerics probes (16384+2^−16−16384, sums 32760/32768, exponent-sum −16/−17, ties).
- **Source:** ane
- **Status:** open

### GAP-NEW-43 (P1)
- **Question:** Can MTLSharedEvent / IOSurfaceSharedEvent sync GPU and ANE without CPU round trips?
- **Why it matters:** Hybrid plans pay only if handoff is under ~0.1-0.4 ms.
- **Known now:** see source family notes.
- **How to close:** Class-dump AppleNeuralEngine read-only; _ANEChainingRequest signalEvents with an IOSurfaceSharedEvent shared with Metal.
- **Source:** ane, private-apis
- **Status:** open

### GAP-NEW-44 (P1)
- **Question:** Does weight patching/reload without recompile work on macOS 26.5.2 / h16g (Orion yes on M4 Max, maderix no on M5)?
- **Why it matters:** Decides whether 48 visits share one program per physical layer or eat the ~128-program cap.
- **Known now:** see source family notes.
- **How to close:** Run maderix test_weight_reload.m / test_weight_patch.m plus IOSurface-weights-as-input with a canary.
- **Source:** ane
- **Status:** open

### GAP-NEW-45 (P2)
- **Question:** How many dense Inkling layer visits fuse into one ANE program before compile time or the compiler blows up?
- **Why it matters:** ~0.1 ms floor × 48 visits makes per-layer programs useless.
- **Known now:** see source family notes.
- **How to close:** Generate MIL for 1/6/12/24 dense sub-blocks at seq 128; time ANECCompile default vs #57 flags.
- **Source:** ane
- **Status:** open

### GAP-NEW-46 (P2)
- **Question:** Do self-compiled ANECCompile .hwx files load via _ANEModel without aned recompiling on this OS (vs Bryngelson 0xe00002e2)?
- **Why it matters:** Would remove cold compile cost and the ~119-compile cap.
- **Known now:** see source family notes.
- **How to close:** Reproduce maderix #57 steps; compare output bits.
- **Source:** ane
- **Status:** open

### GAP-NEW-47 (P1)
- **Question:** Does unentitled _ANEClient / _ANEInMemoryModel compile+evaluate work on macOS 26.5.2?
- **Why it matters:** Decides whether PV-ANE is usable at all from ix-apple-private.
- **Known now:** see source family notes.
- **How to close:** Minimal 1-op MIL via modelWithMILText in a scratch binary; record error codes.
- **Source:** private-apis
- **Status:** open

### GAP-NEW-48 (P2)
- **Question:** Does SME2 BFMOPA/BFDOT round IEEE-style or with non-IEEE BF16 semantics when FEAT_EBF16=0?
- **Why it matters:** Decides whether SME can run cspec ops in exact mode (GAP-SME-03).
- **Known now:** see source family notes.
- **How to close:** Read Arm ARM pseudocode under FPCR.EBF; crafted bf16 pairs bitwise vs ix-ref.
- **Source:** gpu-cpu-hw
- **Status:** open

### GAP-NEW-49 (P1)
- **Question:** Does B=1 decode run at the top GPU clock, or does light-load clock policy lower it?
- **Why it matters:** Rigel and metal-cost-probe show clock bimodality; would undercut bandwidth-bound decode estimates.
- **Known now:** see source family notes.
- **How to close:** IOReport GPU frequency sampling during decode-like GEMV chains.
- **Source:** gpu-cpu-hw
- **Status:** open

### GAP-NEW-50 (P1)
- **Question:** Is AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1 effective on M4 Max / macOS 26.5, and what does it change?
- **Why it matters:** Long prefill chunks and 512K runs.
- **Known now:** see source family notes.
- **How to close:** Run P-WD with and without the env var, display on/off.
- **Source:** gpu-cpu-hw
- **Status:** open

### GAP-NEW-51 (P3)
- **Question:** Is moving to macOS 27 / Xcode 27 (Metal 4.1) worth it given fp8 MPP is emulated on M4 and macOS 27 adds timeout and IOReport regressions?
- **Why it matters:** OS change is a system change needing user approval.
- **Known now:** see source family notes.
- **How to close:** List 4.1-only features we would use; Rigel 4.1 findings.
- **Source:** gpu-cpu-hw, private-apis
- **Status:** open

### GAP-NEW-52 (P2)
- **Question:** Does root make AMC Stats byte counters subscribable on M4 Max / 26.5.2?
- **Why it matters:** Exact per-agent DRAM bytes to validate the byte model.
- **Known now:** see source family notes.
- **How to close:** With the user's approval, run the scratchpad iorsample2 binary under sudo once (read-only).
- **Source:** private-apis
- **Status:** open

### GAP-NEW-53 (P1)
- **Question:** How accurate is the PMP AMCC histogram average vs a known-byte bandwidth kernel?
- **Why it matters:** Only unprivileged DRAM bandwidth signal; error unknown.
- **Known now:** see source family notes.
- **How to close:** Quiet machine; memcpy with known bytes vs Σ(bin centre × count)/Σcount (bucket 0 as underflow).
- **Source:** private-apis
- **Status:** open

### GAP-NEW-54 (P3)
- **Question:** Can AGXCompilerCore AIRNTEmitAssembly (or an env-var dump) produce G16 assembly?
- **Why it matters:** Only route to G16 machine code (GAP-GPU-10).
- **Known now:** see source family notes.
- **How to close:** Find the option behind the "compiler assembly" format string; applegpu-nt -save-temps on a metallib for applegpu_g16s.
- **Source:** private-apis
- **Status:** open

### GAP-NEW-55 (P2)
- **Question:** Which IOReport/CLPC energy sources stay valid if the machine updates to macOS 27?
- **Why it matters:** joules/token breaks silently on 27.
- **Known now:** see source family notes.
- **How to close:** Pin OS in bench header; port macmon/macpow CLPC ID tables for T6041.
- **Source:** private-apis
- **Status:** open

### GAP-NEW-56 (P2)
- **Question:** Acceptance of incoai DFlash2 and the instruct DSpark head on Base, and do their licences allow use?
- **Why it matters:** Two ready-made drafters trained on instruct features.
- **Known now:** see source family notes.
- **How to close:** Offline acceptance from ix-ref captures at visits 5, 23, 41, 48.
- **Source:** papers-community
- **Status:** open

### GAP-NEW-57 (P3)
- **Question:** Reddit r/LocalLLaMA Inkling threads (unreachable via curl).
- **Why it matters:** Community Mac traps; TML staff posted there.
- **Known now:** see source family notes.
- **How to close:** Browser tool or an HF dataset of LocalLLaMA posts.
- **Source:** papers-community
- **Status:** open

## Q. Attention kernels (spec/14)

### GAP-ATT-01 (P1)
- **Question:** How often does bounded-max softmax (AT-01) need its fallback on real activations?
- **Why it matters:** Decides whether one-pass, no-rescale attention is the default.
- **Known now:** Bound |s| ≤ 61.3τ [M weights]; GPU flushes fp32 denormals [M].
- **How to close:** Run ix-ref on a prompt set, log M_t − rowmax per (layer,head,token).
- **Done when:** Fallback rate per layer [M].
- **Status:** open

### GAP-ATT-02 (P1)
- **Question:** Best attention tile (Br, Bc, simdgroups) and achieved MMA utilisation for d=128 on M4 Max.
- **Why it matters:** Prefill attention is MMA-bound.
- **Known now:** MMA peak 15.6 TFLOPS [M]; threadgroup memory 32 KB [S].
- **How to close:** Sweep tiles with a prototype kernel under ixprobe.
- **Done when:** TFLOPS per tile shape [M].
- **Status:** open

### GAP-ATT-03 (P1)
- **Question:** Accuracy (ulp vs correctly rounded) of precise::exp2, fast::exp2, fast::exp on M4.
- **Why it matters:** AT-12 and cspec exp definition.
- **Known now:** Rates measured: exp2 precise = fast = 1.94 T/s [M].
- **How to close:** Exhaustive or dense sweep over the softmax input range vs CPU mpfr/double.
- **Done when:** ulp table [M].
- **Status:** open

### GAP-ATT-04 (P2)
- **Question:** Is any async global→threadgroup copy (simdgroup_async_copy or private equivalent) usable on M4?
- **Why it matters:** The only way to get FA3-style load/compute overlap.
- **Known now:** Undocumented.
- **How to close:** Check MSL headers and the metal compiler; probe in ix-apple-private if private.
- **Done when:** yes/no + speedup [M].
- **Status:** open

### GAP-ATT-05 (P2)
- **Question:** Does the M4 GPU have int8 or fp8 matrix multiply exposed anywhere?
- **Why it matters:** FA3 FP8 path analogue (L4 only).
- **Known now:** No fp8 in MSL simdgroup types [S].
- **How to close:** MSL 4 tensor ops / MPP docs + probe.
- **Done when:** Table [M].
- **Status:** open

### GAP-ATT-06 (P2)
- **Question:** bf16 simdgroup MMA throughput vs fp16.
- **Why it matters:** bf16 KV and weights could skip conversion.
- **Known now:** bf16 MMA exists [M]; first throughput probe was optimised away by the compiler (>100 TFLOPS, untrusted).
- **How to close:** Use the loads-from-device pattern of probes/mma.swift with bfloat.
- **Done when:** TFLOPS [M].
- **Status:** closed
- **Findings:**
  - [M] ix-metal: simdgroup_matrix<bfloat> 12.95 TFLOPS vs half 15.61 (−17%); MPP matmul2d bf16 15.16 vs fp16 15.24 TFLOPS at 4096³ (probes/results/METAL-UNDOC.md).

### GAP-ATT-07 (P2)
- **Question:** Split-KV crossover: at which context and batch does split decode beat one threadgroup per (head, row)?
- **Why it matters:** Plan table entry for decode.
- **Known now:** Commit latency ~98 µs, dispatch 1.2 µs [M].
- **How to close:** Prototype sweep.
- **Done when:** Crossover table [M].
- **Status:** open

## R. Performance search (spec/15)

### GAP-PS-01 (P1)
- **Question:** Acceptance rate of prompt-lookup, Instruct DSpark and DFlash2 drafts on the base model?
- **Why it matters:** Spec decode is the only way past the bandwidth ceiling in EXACT mode; MoE makes verification expensive.
- **Known now:** Verify of k tokens costs like batch k [E].
- **How to close:** Run ix-ref on a prompt set.
- **Done when:** Acceptance per drafter per domain [M].
- **Status:** open

### GAP-PS-02 (P2)
- **Question:** Is there an exact shortcut for the 0.93 GB unembed read at B=1?
- **Why it matters:** 17% of decode bytes.
- **Known now:** None known.
- **How to close:** Literature + proof attempt.
- **Done when:** Yes with proof / no.
- **Status:** open

### GAP-PS-03 (P1)
- **Question:** Calibrated simulator error per cell.
- **Why it matters:** Pruning quality.
- **Known now:** Untested.
- **How to close:** Predict, then measure 50 plans.
- **Done when:** Rank error ±10% [M].
- **Status:** open

### GAP-PS-04 (P2)
- **Question:** Are pass-2/3 loop weight reads served from SLC?
- **Why it matters:** Changes the decode byte count.
- **Known now:** SLC effect ~40–64 MB [M]; loop core weights are far larger [E].
- **How to close:** GPU counters on a loop-only kernel.
- **Done when:** Hit rate [M].
- **Status:** open

### GAP-PS-05 (P1)
- **Question:** Thermal throttle curve for 10–30 min sustained decode and prefill.
- **Why it matters:** Ceilings must hold soaked.
- **Known now:** Unknown.
- **How to close:** ixprobe long run with powermetrics-free timing drift.
- **Done when:** tok/s vs time [M].
- **Status:** open
