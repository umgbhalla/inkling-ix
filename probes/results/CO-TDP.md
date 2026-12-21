# Co-execution, shared-memory contention and TDP limits — web research + local M4 Max probe

Date: 2026-12-21. Machine: Mac16,6 Apple M4 Max 64 GB, macOS 26.5.2 (25F84), AC power, display asleep [M].
Tags: [M] measured on this Mac, [S] primary source opened/fetched today, [E] estimate/derived, [unverified] claim not checked.

## Bottom line: should compute be fragmented across GPU / ANE / CPU?

**Per-op / per-layer fragmentation: no, not for decode, and only coarse-grained pipelining for prefill.**

1. **Decode is DRAM-bandwidth-bound, and all three units share one memory bus.** Splitting decode work adds
   compute but not bandwidth. FusionML's abstract states it directly: "decode cannot benefit, bound by shared
   bandwidth co-execution does not add"; MacPaw measured concurrent weight reads on ANE+GPU raising aggregate
   bandwidth only 5/11/5% over GPU alone on M2/M3/M4 Pro, and "dividing the weight reads of one decoding step
   between the units yielded no gain" [S].
2. **Local M4 Max proof of the shared-bus coupling:** GPU 1 GiB read alone **510.4 GB/s**; with a
   DRAM-streaming ANE matmul (302 MB weights, 107 GB/s ANE traffic) GPU read fell to **384.9 GB/s (−24.6%)**
   while the ANE stayed flat (13.67→13.80 TFLOPS) [M]. This matches alexpospekhov's Inkling port: concurrent
   ANE drafter cut GPU bandwidth by 13.4% ("both engines share the same memory fabric"); their 512 MiB
   GPU stream + ANE DSpark test dropped GPU 337.1→291.9 GB/s (−15.5%) while ANE stayed −1.2%, verdict **DO NOT**
   move DSpark to ANE or overlap DRAM-spilling ANE with GPU decode [S].
3. **Dispatch/handoff overhead kills fine granularity.** Local Core ML ANE floor ~120 µs p50 for a tiny graph
   (transpose 0.59 MB), GPU commit→complete p50 72 µs, CPU↔GPU shared-event round trip p50 71 µs [M]. FusionML:
   "ANE dispatch overhead excludes it at layer granularity"; Anemll M6: ANE fixed start-up 0.20–0.27 ms per call
   + streaming ~170 GB/s; 10 calls = 2.0–2.5 ms of start-up alone [S]. Per-op splitting across 48 visits would
   be dominated by sync/launch.
4. **TDP/power is additive, not free.** Local all-three 10 s run: GPU MMA 15.61→14.99 TFLOPS (−4.0%), CPU SME
   8.43→8.40 TFLOPS (−0.4%), ANE 9.51→10.64 TFLOPS (no slowdown; run-to-run clock noise) [M]. SoC rails:
   GPU 83.2 W + CPU 8.6 W + ANE 2.2 W + DRAM 1.4 W ≈ **95 W** (GPU alone 77.5 W) [M]. That is inside the
   16-inch M4 Max envelope for a short burst (~120–144 W system peak), but sustained all-unit load will run
   into the ~120 W system/thermal ceiling (CPU PL1 50 W, GPU TDP 75 W, 140 W adapter) [S notebookcheck].
   ANE is the efficiency winner (~2 W for 9.5–13.7 TFLOPS ≈ 4.8 TFLOPS/W) vs CPU SME (~7.6 W for 8.4 TFLOPS
   ≈ 1.1 TFLOPS/W) and GPU (~77.5 W for 15.6 TFLOPS ≈ 0.20 TFLOPS/W) [M].
5. **Where fragmentation *is* sensible:**
   - **Prefill only, coarse chunks/pipelined:** MacPaw co-prefill (ANE + GPU share prefill) gave 2.3× lower
     TTFT on M4 Pro and pipelined prefill reached 2,630 tok/s ≈ ANE 1,584 + GPU 982 (compute-bound rates add);
     FusionML CPU+GPU row-split prefill gave 1.15–1.38× block speedup and 1.18–1.25× TTFT on Qwen2.5-7B,
     token-identical, but **decode unchanged** [S]. Prefill is compute-bound, so units can add compute; the
     coupling is memory queueing and sync overhead.
   - **ANE for vision ViT / sidecars / low-power modes:** alexpospekhov runs the 318M Inkling Vision ViT on ANE
     at 18.5 ms/crop (3.61× vs MLX GPU, zero GPU RAM), outside the token decode loop [S]; MacPaw: ANE-only
     lowest energy on every Mac, projected battery 1.5–1.8× longer (13.0 h vs GPU 7.1 h), 2.1–2.9× lower power
     (17.6 W vs 37–51 W) [S].
   - **Static dense subgraphs of MoE on ANE (research):** NPUMoE offloads dense static computation to NPU with
     CPU/GPU fallback for dynamic routing; on M2 Ultra/Max with Phi-3.5-MoE, Phi-tiny-MoE, Qwen3-30B-A3B:
     prefill latency 1.32–5.55×, energy 1.81–7.37×, CPU cycles 1.78–5.54× better [S arXiv 2604.18788]. For
     Inkling, router topk/argmax/cumsum are not ANE-supported [M], and ANE fp16 accumulation is L4-only
     (see ANE.md) — so this would be a lossy/FAST path, not exact mode.
   - **Speculative decoding with a drafter on idle compute:** spends idle compute to save bandwidth per
     accepted token (FusionML calls this the idle-unit opportunity); do **not** run a DRAM-streaming ANE drafter
     concurrently with GPU decode (alexpospekhov dropped it for that reason).

## Local M4 Max measurements [M]

Probes: `probes/gpu_load.swift`, `probes/sme_load.c`, `probes/npu/ane_load.swift`,
`probes/npu/gpu_memload.swift`, `probes/prv/ioreport_energy.c`. Raw files: `probes/results/TDP-*.txt`.
IOReport `Energy Model` sampled without sudo; values mJ over the window (GPU Energy nJ agrees).

| Run (10 s unless noted) | Throughput | GPU rail | CPU rail | ANE rail | DRAM rail | total rails |
|---|---:|---:|---:|---:|---:|---:|
| Idle (5 s) | — | 0.87 W | 0.23 W | 0 | 0.29 W | ~1.4 W |
| GPU half-MMA alone | 15.61 TFLOPS | 77.5 W | 0.14 W | 0 | 0.57 W | ~78 W |
| ANE matmul alone (2304×2304×3072) | 9.51 TFLOPS | 1.34 W | 1.71 W | 1.97 W | 1.05 W | ~6.1 W |
| CPU SME f16 alone (12 threads) | 8.43 TFLOPS | 3.05 W | 7.56 W | 0 | 0.66 W | ~11.3 W |
| **All three concurrent** | GPU 14.99, SME 8.40, ANE 10.64 TFLOPS | 83.2 W | 8.57 W | 2.18 W | 1.39 W | **~95.3 W** |

- Throughput deltas all-three vs solo: GPU **−4.0%**, SME **−0.4%**, ANE +11.9% (noise/clock; no slowdown).
- All-three rails are almost exactly additive vs solo sums (~95 W), i.e. no superlinear power penalty in a 10 s
  burst, but the GPU rail is already at/above the 75 W GPU TDP spec and total SoC rails ~95 W.
- **Memory contention (6 s GPU 1 GiB read):** alone **510.4 GB/s**; concurrent with ANE streaming 302 MB weights
  (13.7 TFLOPS, ~107 GB/s ANE DRAM) **384.9 GB/s (−24.6%)**; ANE unchanged 13.67→13.80 TFLOPS [M]. The ANE
  wins memory arbitration; the GPU loses.
- Earlier clean sustained 30 s AC GPU-only run: 15.56 TFLOPS stable (no throttling over 30 s) [M]; 10 s all-unit
  run above is a burst, not a thermal soak.

## Web sources [S]

| Source | Key numbers / claims |
|---|---|
| **FusionML** — Om Mohite, arXiv:2607.22785 (2026-07-24), https://arxiv.org/html/2607.22785 | CPU+GPU co-execution helps prefill only: 1.15–1.38× decoder-block prefill, 1.18–1.25× TTFT on Qwen2.5-7B, token-identical; decode cannot benefit (shared bandwidth); ANE dispatch overhead excludes layer-granularity; precision-matched training loses 0.86–0.97×; lazy-graph serialization 0.66× vs 1.38× materialized / 1.34× eager boundary; runtime gate self-defeating under memory pressure. |
| **alexpospekhov/inkling-2-mini-apple-silicon** — HF blog 2026-12-06 + docs/DECISION_LOG.md, https://huggingface.co/blog/alexpospekhov/inkling-2-mini-apple-silicon | M3 Max Pure Core AI 68.8 tok/s (66.4 on b3), 2.4–2.9 GB dirty RAM, 18.6 GB clean mmap weights; Swift 6+mlx-swift 65.7 tok/s lossless / 76.3 mean / 95.4 JSON, 768K sparse context 52.5 tok/s. ANE Vision ViT 18.5 ms (320 crop) / 35.9 ms (480×320), 3.61× vs MLX GPU, PSNR 51.01 dB. ANE drafter concurrent with GPU decode backfired: shared memory fabric cut GPU bandwidth 13.4%; DSpark 124–249 MB overflows ANE 32 MB SRAM; M3 Max ANE DRAM ~60–65 GB/s (~16% of 400 GB/s GPU); GPU stream + ANE DSpark: GPU 337.1→291.9 GB/s (−15.5%), ANE −1.2%; verdict reserve ANE for Vision/sidecars, not decode. |
| **ANEMLL Forge** — "Two accelerators, one memory" M6 contention study (2026-11-18), https://github.com/Anemll/anemll-forge/blob/v8-gpu-ane-prefill/research/v8_prefill/ARTICLE_CONTENTION_M6.md | Coupling is DRAM, not power/clock/SLC: GPU stays at 1735 MHz in every pair; pairs drawing most power slow least; memory stream at 2 W slows partner more than matrix work at 21 W; ANE usually wins memory arbitration; ANE slows 30–45% after ~4 min continuous heat while GPU does not; real prefill uses ~3/4 memory bandwidth; short-context split fits ~125 GB/s of ~155, long-context attention+FFN asks 178 GB/s → attention +42–46%, FFN +15–32%. (M6, not M4 Max; mechanism matches our local −24.6% GPU contention.) |
| **MacPaw Research** — "LLM Inference on the Apple Neural Engine" (2026-10-10), https://research.macpaw.com/publications/llm-inference-apple-neural-engine | Heterogeneous constrained by shared memory: concurrent weight reads raise aggregate bandwidth only 5/11/5% over GPU alone on M2/M3/M4 Pro; dividing weight reads of one decode step gives no gain. Prefill compute-bound: co-prefill 2.3× lower TTFT on M4 Pro; pipelined prefill 2,630 tok/s ≈ ANE 1,584 + GPU 982. Split execution (weights ANE, attention GPU) wins at 8K+ context (20–24% faster than GPU 4-bit at 58–61% less energy on M4 Pro). ANE-only lowest energy every Mac; projected battery 1.5–1.8× longer (13.0 h vs 7.1 h); 2.1–2.9× lower power (17.6 W vs 37–51 W). |
| **dual-path-inference** — MidasMulli (2026-03-16, M5 Air), https://github.com/MidasMulli/dual-path-inference | Qwen 3.5 9B (GPU/MLX) + Llama 3.2 1B (ANE/CoreML) concurrently: GPU 23.4→19.9 tok/s (−15.0%), ANE 53.8→45.7 (−15.1%), combined 65.6 vs 77.2 solo sum; both lose ~15% to shared memory bus; ANE ~2 W vs GPU ~15–20 W. |
| **NPUMoE** — arXiv:2604.18788, https://arxiv.org/html/2604.18788 | Apple Silicon NPU MoE offload: dense static computation to NPU, CPU/GPU fallback for dynamic ops; static tiers, grouped expert execution, load-aware graph residency; M2 Ultra/Max on Phi-3.5-MoE, Phi-tiny-MoE, Qwen3-30B-A3B: prefill latency 1.32–5.55×, energy 1.81–7.37×, CPU cycles 1.78–5.54× better. |
| **SqueezeBits Yetter** (2025-08-26), https://blog.squeezebits.com/disaggregated-inference-on-apple-silicon-npu-prefill-and-gpu-decode-67176 | Disaggregated ANE prefill + GPU decode: ANE/Core ML improves TTFT; MLX/GPU better TPOT/decode. |
| **Notebookcheck M4 Max 16" review** (2024-12-11), https://www.notebookcheck.net/Apple-MacBook-Pro-16-M4-Max-review-The-M4-Max-is-one-of-the-fastest-mobile-processors.929593.0.html | M4 Max CPU 57 W PL2 / 50 W PL1 sustained, GPU 75 W TDP (max 75 W, often 60 W), 140 W adapter; system max ~144 W then ~120 W sustained; under simultaneous CPU+GPU load cooling limits performance; SLC listed 48 MiB (matches our 32–48 MB knee). |
| **Apple Support Mac Studio power** (2025-03-12), https://support.apple.com/en-us/102027 | M4 Max 14c/32c Mac Studio: idle 6 W, max 145 W from wall. |
| **Eclectic Light** (2025-01-06), https://eclecticlight.co/2025/01/06/power-modes-and-apple-silicon-gpus | M4 Max 40c GPU max ~50 W observed; CPU NEON FP 33 W, FP matrix 36 W; Low Power caps GPU ~33% / CPU ~80%; High Power = more aggressive fans for longer sustained power. |
| **Reddit r/macbookpro** (2024-12-21), https://www.reddit.com/r/macbookpro/comments/1hj3m0p/m4_max_is_draining_167w_powersystem_total | Users report M4 Max peaks 140–167 W system, battery assist above 140 W adapter, fast throttling; one user reports Low Power ~35–45 W system (CPU 9 W + GPU 9 W + ANE 20 W). |
| **MacRumors 14" M4 Max throttling thread** (2024-11-27), https://forums.macrumors.com/threads/14-m4-max-unbinned-thermal-throttling-share-your-benchmarks.2444147 | 14" M4 Max Cinebench 10–20% below 16" reviews; chassis/cooling matters. |

## What this means for inkling-ix plans

- **Decode plan:** keep the 48-visit decode loop on the GPU (or one matched engine) for exact mode; do not
  split decode ops/layers across ANE/CPU. The 5.5 GB/token stream is bandwidth-bound; co-execution cannot add
  bandwidth. Speculative decoding (GPU drafter or CPU/SME exact drafter where it does not stream DRAM) is the
  only sensible use of idle compute, and even then watch DRAM traffic.
- **Prefill plan:** coarse chunked co-prefill is worth prototyping: GPU+CPU row-split (FusionML, same rounding
  tree needed for L1; otherwise L4 measured) or GPU+ANE pipelined dense chunks (MacPaw/NPUMoE); ANE graphs must
  be large/fused (startup ~0.12–0.27 ms per call) and must avoid topk/argmax/cumsum fallbacks and DRAM-streaming
  overlap with GPU decode. Exactness: ANE fp16 accumulate is L4-only; CPU SME fp32 order differs from cspec.
- **Vision/sidecars:** ANE is clearly right for the 318M vision tower outside the decode loop (community
  Inkling port: 18.5 ms/crop, zero GPU RAM, 3.61× vs GPU).
- **Thermals/TDP:** budget sustained system ~120 W (16" MBP) / 140–145 W peak; GPU alone ~77 W; all-units ~95 W
  SoC rails for short bursts. Add a 10+ min all-unit thermal soak to PERF-02/CO-03 (our 10 s and 30 s runs show
  no throttling yet; web M6 shows ANE −30–45% after ~4 min heat, not measured on this M4 Max yet).
- **Cost model:** add a shared-DRAM bandwidth term coupling units (GPU loses 15–25% when ANE streams DRAM) and
  per-call ANE startup (~0.12 ms Core ML floor, 0.20–0.27 ms M6 e5rt per Anemll), not just per-unit FLOPs/bytes.
