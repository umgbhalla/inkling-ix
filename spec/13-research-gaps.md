# 13. Research gaps (honest inventory)

Everything below is NOT properly researched yet. "Search-summary" means the claim came from a web-search summary
with the source not opened. Treat every such claim as unverified until a packet closes it.

## A. Neural Engine (NPU): almost nothing known
- Never measured on this Mac. Throughput, latency per dispatch, compile time: unknown.
- Apple's M4 figure (38 TOPS, int8) is from memory, not checked for M4 Max.
- Supported ops, dtypes (fp16? int8? bf16?), max tensor sizes, on-chip SRAM size: unknown.
- Can it run gather (MoE expert selection), dynamic shapes, a growing KV cache? Unknown.
- Zero-copy sharing with GPU buffers (IOSurface): unknown.
- Core ML (public) vs _ANEClient / Espresso e5rt (private): capability difference unknown.
- Prior work (maderix/ANE, Orion arXiv 2603.06728, ANEForge 2606.17090, ANE architecture paper 2606.22283, mweinbach/ane, ane-infer): search-summary only, none read.

## B. CPU / SME2
- SME2 present [M sysctl], but: number of SME units per cluster, ZA tile size behaviour, streaming-mode entry/exit cost, bf16/fp16 throughput (one study says SME on M4 is mostly fp32-fast): search-summary / unknown.
- Accelerate / BNNS use of SME on M4: unknown.
- KleidiAI / SMEPilot claims: search-summary only.

## C. GPU
- Real DRAM bandwidth: unmeasured (546 GB/s is Apple's spec).
- System-level cache (SLC) size on M4 Max: unknown.
- bf16 vs fp16 simdgroup-matrix throughput on M4 (native or emulated bf16?): unknown.
- Metal 4 tensor API on M4: what it accelerates without M5 neural accelerators: unknown.
- Barrier, dispatch, command-buffer latency; watchdog limit; occupancy limits: unmeasured.
- Shader ISA (G16) and what the Metal compiler emits: undocumented, not inspected.

## D. Shared memory between GPU + CPU + NPU
- How much each unit slows the others when running at once: no data at all.
- Cross-unit sync latency: unmeasured.

## E. Model correctness
- refmath.md written by an agent from SGLang code; spot-checked only. Red-team errata listed but not folded in.
- FP4 nibble order, MXFP8 scale layout, BOS behaviour, conv dtype, pass-index question: unresolved.
- No forward pass has been run by us. No logits compared to anything.
- Whether llama.cpp (ggml-org GGUF) or MLX (PR #2086, unmerged) load the BASE checkpoint correctly with 3 passes: untested.
- Vision tower: ignored.

## F. Goodfire work
- Read by a subagent and partly by me (first ~9K chars). Appendix details not personally verified.
- Whether Goodfire released code or data: unknown.
- Which of their results hold on Base: unknown until run.

## G. Verification tooling
- Anneal: README read; alpha; never installed or run. Supported Rust subset in practice: unknown.
- TensorLean, VeriTile, TorchLean, FloatLib, Hesper, VerifiedGPU, LePallas: search-summary only; none cloned or built.
- Lean version pins (v4.37.0 + FloatLib's mathlib) checked by a subagent via gh api, not built here.
- How hard each theorem in spec/04 really is: estimated, not attempted.

## H. Speculative decoding for Base
- Acceptance rates of n-gram, 2-pass self-draft, instruct DSpark head on Base: unknown.
- Cost of verifying k tokens on MoE (union of experts): formula only, no data.

## I. Private Apple APIs
- Only a directory listing of PrivateFrameworks. No class-dump, no symbol inventory.
- IOReport channels available on M4 Max / macOS 26.5.2: not enumerated.
- AGXGPURawCounter schema: unknown.

## J. Performance numbers
- Every tok/s figure is an estimate from a byte count. None measured.
- Competitor speeds (llama.cpp, MLX, Strata) on this Mac: not measured.
- Thermal and power behaviour: nothing measured.

## K. Secondary sources
- Benchmarks of Inkling 2 Mini (Artificial Analysis, MindStudio, llm-stats) are aggregator numbers, some conflicting.
- FlashAttention-4, spec-decode papers, looped-KV papers: search-summary only.

## L. My own review
- The 98K-character research plan (docs/research/PLAN_FINAL.md) was produced by agents. I read its structure and key sections, not every claim.
