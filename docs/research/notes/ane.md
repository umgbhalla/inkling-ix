# ANE (Apple Neural Engine) research notes — source family "ane"

Written 2026-12-21 for inkling-ix. Scope: GAP-ANE-01..08 (spec/13-research-gaps.md). Tags: [M] measured on this machine, [S] primary source read (link + section), [E] estimate, [unverified] claim by someone else not checked here.
No benchmarks were run (other agents are measuring). The only local action was a read-only `ioreg` query.

## 0. Bottom line for inkling-ix (read this first)

- This machine's ANE is **h16g, 16 "NE cores" (Apple count), ANEVersion 208 / minor 17, CPU subtype 7, driver com.apple.driver.AppleH16ANEInterface** [M] (`ioreg -r -n H11ANE -l`, DeviceProperties). Minor 17 matches the TD layout v17 that 751K reports for h16g [S].
- **Peak fp16 ≈ 18.6–19 TFLOPS on an M4 ANE with deep fused conv graphs** [S maderix README; Orion Table 1], ≈ 10.9 TFLOPS was a community M4 Max run of the same probe at a shallower config [S maderix benchmarks/ANE_BENCHMARK_REPORT.md]. **W8A8 int8 ≈ 35 TOPS (1.88x fp16)** [S maderix README, M4 H16G]. Weight-only int8 gives no compute speedup, only bytes [S Bryngelson ch7, 751K ch7]. Arithmetic check: 16 NE × 256 fp16 MAC/cycle × 2 × 2.364 GHz (top of compiler's h16g freq table) = 19.4 TFLOPS [E from 751K §4.4/§4.5 numbers]; × 2 for int8 = 38.7 TOPS ≈ Apple's 38 TOPS [E].
- **ANE weight-read bandwidth on M4 ≈ 67 GB/s** [S 751K §7.5, measured on base M4]. M4 Max ANE bandwidth: **unknown** (not measured by anyone I read). If it is similar, Inkling decode (~1.7–2 GB active weights/token, spec estimate) is ≥ 25–30 ms/token on the ANE alone [E] vs ~3.5 ms at GPU DRAM speed [E]. **ANE is not a decode engine for this model.**
- **Per-call fixed cost ≈ 0.07–0.4 ms** depending on source/chip/API (table in §3). 48 layer visits/token as separate programs ⇒ ≥ 5 ms/token in dispatch alone [E]. Must fuse many layers per program or not use ANE in decode.
- **Numerics are NOT "fp16 only"**: fp16 inputs/weights/outputs, but the MAC accumulator is wide. On M4 it is a **32-bit fixed-point Q15.16 accumulator that overflows to +inf at |acc| ≥ 32768, irreversibly, with half-away-from-zero output rounding** [S 751K ch8, repeated on M4 as control; maderix issue #55]. Bryngelson measured "fp32-class" accumulator + RNE on M1 [S]. Either way: **not bit-compatible with any IEEE cspec → ANE is L2/L4 only, never exact mode.**
- **MoE routing ops are hostile**: dynamic-index gather/scatter and int32 ops have no ANE path [S 751K §5.2; Bryngelson §4.2]; top-k fails direct compile for h16g and is 170–200x slower than the segmenter estimates when Core ML places it [S 751K §5.2]. Router + gather must stay on GPU/CPU.
- **Realistic ANE roles**: (a) dense-only prefill sub-blocks (attention projections, small dense FFN, embeddings→lens heads) at batch ≥ 128 tokens; (b) a separate small draft model (no MoE) for speculative decoding; (c) interpretability side-computations (logit-lens projections over many tokens) off the GPU critical path. All three are L2/L4.

## 1. Sources actually opened

| # | Source | Link | What I read | Tags |
|---|---|---|---|---|
| A | Bryngelson, "Apple Neural Engine: Architecture, Programming, and Performance", arXiv 2606.22283 v2 (303 pp) | https://arxiv.org/abs/2606.22283 , HTML https://arxiv.org/html/2606.22283 | abstract, ch1, ch2.2–2.7, ch3 (numerics), ch4.1–4.4 (limits), ch5 summary, ch6, ch7 summary + 7.5, ch8 summary, ch9.1–9.4, ch12.1–12.2 (+ Table 12.1), ch14 (LLM), ch19 summary + 19.5, ch21.1, device tables (Appx). Silicon measured: **M1 and M5 only**; M4 rows are decompile-derived/predicted (Table 12.1). | [S] |
| B | Kumaresan, "Orion", arXiv 2603.06728 v1 | https://arxiv.org/abs/2603.06728 , https://arxiv.org/html/2603.06728 | full text. Platform: **Mac Studio M4 Max**, macOS 15. | [S], several internal inconsistencies |
| C | Bryngelson, "ANEForge", arXiv 2606.17090 v2 | https://arxiv.org/abs/2606.17090 | full text. Platform: M5 Pro (timings), M1 Max/M2 Pro (Table 7). | [S] |
| D | maderix/ANE repo, HEAD d91c9845c078 (2026-03-10) | https://github.com/maderix/ANE | README, benchmarks/ANE_BENCHMARK_REPORT.md, benchmarks/community_results.json, training/m5result.md, inmem_peak.m; issues #46 #47 #55 #56 #57 (bodies + comments); PR list | [S]/[unverified] community numbers |
| D-wiki | maderix/ANE wiki | https://github.com/maderix/ANE/wiki | **Does not exist** (wiki git clone "Repository not found"; URL redirects to repo). The "5–9% utilisation" and "elementwise falls back to CPU" claims are in the **README**, not a wiki. | — |
| E | maderix Substack Part 1 (reverse engineering), Part 2 (benchmarks), Part 3 (training) | https://maderix.substack.com/p/inside-the-m4-apple-neural-engine , …-615 , …-c8b | Part 1 + Part 2 text (tables were images, not extracted). M4 Mac mini. | [S] |
| F | mweinbach/ane | https://github.com/mweinbach/ane | README + file list: an **older fork of maderix/ANE** (same README text, "~2-3% of peak", single-layer 9.3 ms/step). No independent findings. | [S] |
| G | thebasedcapital/ane-infer, HEAD 7d93fddf (2026-10-02) | https://github.com/thebasedcapital/ane-infer | README, docs/ane-internals.md. Platform: **M5**, macOS 26.3. | [S]/[unverified] |
| H | hollance/neural-engine, HEAD beef0000ab38 (2026-10-04) | https://github.com/hollance/neural-engine | docs/supported-devices.md, 16-bit.md, unsupported-layers.md, programming-ane.md | [S] (Core ML-level, partly guesses per its own warning) |
| I | 751K, "Apple Neural Engine Microarchitecture Study (M6)", with **M4 control experiments** | https://751k.github.io/Apple-Neural-Engine-Microarchitecture-Study-M6/en/ (linked from maderix issue #55) | §2.1, §4.4–4.6, §5.2 (op support + size limits on M4), §6 (call overhead), §7.5, ch8 (numerics, M4 repeated), §14.3 (Qwen3.5-4B on M4 vs M6) | [S] |
| J | Apple, "Deploying Transformers on the Apple Neural Engine" | https://machinelearning.apple.com/research/neural-engine-transformers | Principles 1–4 | [S] |
| K | Apple Core ML docs (JSON endpoints of developer.apple.com) | https://developer.apple.com/documentation/coreml/mlcomputeunits , …/mlcomputeplan-85vdw , …/mlcomputeplandeviceusage , …/mlstate , …/mlneuralenginecomputedevice/totalcorecount , …/mlmultiarray/init(pixelbuffer:shape:) , …/mlmodelconfiguration/allowlowprecisionaccumulationongpu | summaries only | [S] |
| L | This machine, `ioreg -r -n H11ANE -l` | local | DeviceProperties | [M] |

## 2. Throughput (GAP-ANE-01)

| Claim | Value | Chip | Source | Tag |
|---|---|---|---|---|
| Apple-rated | 38 TOPS (int8/"mixed precision"), 16-core NE, M4/M4 Pro/M4 Max same NE | M4 family | hollance docs/supported-devices.md (M4, M4 Pro, M4 Max sections); Orion §1, Table 1 | [S] (marketing) |
| fp16 peak, deep conv graph | 18.6 TFLOPS (128x conv 512ch 64x64, 14.8 ms) | "M4, H16G" | maderix README "ANE peak throughput" table | [S] |
| int8 W8A8 peak | 35.1 TOPS, 1.88x fp16 (activations quantized with MIL quantize/dequantize; weights constexpr_affine_dequantize) | M4 H16G | maderix README "INT8 W8A8" | [S] |
| fp16 peak | 19 TFLOPS; "INT8 = FP16, no 2x" | M4 Mac mini | maderix Part 2; Orion Table 1 footnote | [S] — **superseded** by maderix's own later W8A8 result and by 751K (512 int8 MAC/NE/cycle). Weight-only int8 really does give ≈1x compute. |
| fp16 single-op | 2048² matmul 5.7 TFLOPS; 4096² 4.0 TFLOPS; single op ~30% of peak; 1x1 conv ~3x faster than matmul | M4 Mac mini | maderix Part 2 | [S] |
| community inmem_peak | M4 Max 10.93, M4 Pro 12.57, M5 12.17–12.44 TFLOPS at "128x conv 512ch sp64" (shallower spatial than README's 64x64) | M4 Max (contributor SethBurkart123) | maderix benchmarks/community_results.json | [unverified] |
| M4 per 751K | "About 18.5 TFLOPS (48 layers, 1024 channels, 64×64, including call overhead)" (taken from maderix Part 4) | M4 | 751K Table 4-5 | [S] secondary |
| MAC geometry | 16 NE per engine; each NE 256 fp16 MAC/cycle or 512 int8 MAC/cycle; ≤16 output channels per NE per pass → latency step at 256→272 output channels | measured on M6, NE count same for H13+ | 751K §4.5, §4.4 | [S] |
| clock | compiler NE frequency table for H16g: 26 states, 504–2364 MHz; DMA freq 534/712/1068 MHz; compiler models 8 DRAM channels, 16 MiB SLC | M4 (h16g) | 751K Table 4-4 | [S] (compiler table; M6 actual clock ran above its table) |
| core-count conflict | Bryngelson Table 12.1/device table: M4 Pro/Max = H16g with **8** "architectural" NE cores (decompile-derived, "predicted"); 751K: field 0x00c = 16 NEs from H13 on, field "8" is accumulator depth, not cores; ioreg here: NumANECores=16 | — | Bryngelson ch12; 751K §4.3, issue #55; ioreg [M] | conflict; treat throughput as measured, not derived from core count |
| prefill (real LLM) | Qwen3.5-4B 4/6-bit palettized via Core ML: prefill 556–570 tok/s (batch 128), decode 18.63 tok/s (2.56 GB/token ⇒ ~48 GB/s, ~70% of 67 GB/s bound) | base M4 Mac mini | 751K Table 14-1, §14.3 | [S] |
| GPT-2 124M | ANE decode 170 tok/s vs CPU 283 tok/s; prefill cached 165 tok/s | M4 Max | Orion Table 9 | [S] |
| energy | ANE zero idle power (hard power gated); ~6.6 TFLOPS/W at peak, 2.8 W | M4 | maderix Part 1/2; 751K ch13 (M6: 0 W idle, 6.2 W per engine full load) | [S] |

Shapes this model needs (2304×1152 experts, 2304×3072 q/k/v-ish) at batch 1..512: **no source measured these on M4 Max** → remains [M]-open.

## 3. Dispatch latency (GAP-ANE-02)

| Path | Latency | Chip | Source |
|---|---|---|---|
| _ANEClient evaluateWithQoS (XPC+IOKit), 256² matmul | 0.101 ms total, ~0.095 ms overhead | M4 Mac mini | maderix Part 2 [S] |
| Orion "single-token dispatch" bare | 0.03 ms (Fig 10) but Table 1 says 0.095 ms and §8.1 says "2.3 ms IOSurface round-trip per dispatch" | M4 Max | Orion [S, internally inconsistent] |
| evaluateWithQoS vs doEvaluateDirectWithModel | 117 µs vs 106 µs | M5 | ane-infer docs/ane-internals.md §3 [S] |
| QoS sweep, 256x256 conv sp64 | eval(1) 0.17–0.22 ms, avg10 0.06–0.11 ms; QoS 0–63 no effect | M5 | maderix training/m5result.md [S] |
| Full call budget | ~190 µs: 25 user+copy, 16 request build, 2–3 doorbell, ~130 firmware round trip, ~10 completion; floor 0.23 ms per eval | M1 | Bryngelson §2.3, §9.3 [S] |
| e5rt fused program | ~90 µs call, ~70 µs floor, flat from 1 to 128 fused ops | M5 Pro | ANEForge abstract, §5.4 [S] |
| Core ML path (sync) | ~30 µs submit + 130–325 µs completion; ~384 µs ANE-idle gap between back-to-back sync calls ⇒ ≤77% busy for 1.3 ms tasks | M6 (M4 not separately quoted) | 751K §6.5, §12 [S] |
| Core ML segmenter threshold | an ANE segment must save ≥0.25–0.375 ms to be chosen | M4 cost model | 751K §5.2 [S] |
| Core ML vs private | Core ML adds 2–4x overhead for small ops | M4 | maderix Part 2 [S] |
| concurrency | driver keeps one firmware command in flight; two submit threads serialize (1.04x) | M1 | Bryngelson §2.4 [S]; ANEForge §7 "single hardware lane" [S]; contrast queueDepth=127 per program (maderix Part 1; ane-infer ivar dump) — 127 is a software in-flight cap, not parallelism |
| fusion | 32 fused conv-relu layers: per-call flat ~0.19 ms; per-op cost 222 µs → 6.3 µs; batch 512: 196 → 1.5 µs/sample | M1 | Bryngelson §9.4 [S] |

## 4. Op / dtype support (GAP-ANE-03) — mapped to Inkling ops

| Inkling op | ANE status | Source |
|---|---|---|
| dense matmul / linear (q,k,v,o,wr, controllers rank-64, lens heads) | native; express as 1x1 conv in [B,C,1,S] layout for ~3x | Bryngelson Table 4.1; maderix Part 2; Apple Principle 1 [S] |
| matmul inner dim | ≤ 32768 OK, ≥ 40000 fails (M4) ; single tensor dim ≤ 65536 (A16/M4 raised from 16384) ; 32K-channel conv (vocab 32000 classifier) rejected in Orion | 751K Table 5-2; Bryngelson Table 12.2; Orion #16 [S]. **Vocab 201024 output projection must be chunked into ≥7 pieces of ≤32768** [E] |
| RMSNorm | rms_norm/l2_norm/layer_norm native (ANEForge fused list; Bryngelson Table 4.1); maderix implements RMSNorm as reduce_sum+pow+mul | [S] |
| softmax | native, hardware max-subtraction (stable) | Bryngelson §3.6 [S] |
| sigmoid, tanh, silu, gelu | native as **33-point piecewise-linear LUTs**; small origin biases (gelu, swish) | 751K §4.5/ch8; Bryngelson §3.6 [S]. Softcap(30·tanh(x/30)), mlp_gate_softcap 4, mlp_up_softcap 25 will carry LUT error → L4 only |
| "gelu" MIL activation | rejected by the private in-memory compiler (Orion constraint #10) but listed as fused op in ANEForge and "three variants of GELU" placed by Core ML on M4 (751K) | conflict by API path [S] |
| exp, rsqrt, sqrt, pow, log | native (ANEForge table 2; Orion IR) | [S] |
| fused SDPA | native layer exists; Apple's public MIL compiler decomposes sdpa into matmul/softmax/matmul; native fused layer reachable only via bridge/native netplist | ANEForge §4 [S]. **SDPA attn_mask silently ignored** on private path | maderix README; Orion #6 [S] |
| gather with dynamic indices (MoE expert select, embedding lookup) | **no ANE path** (index preprocessing is int32) ; static-index gather OK ; hardware gather via texture engine from A14 | 751K §5.2; Bryngelson §4.2, Table 12.2 [S] |
| scatter / one_hot / non_zero / band_part / reduce_prod / mod / cumsum(M4) / sliding_windows / dynamic-start slice | no path | 751K §5.2; Bryngelson §4.2 [S] |
| top-k (router top-8 of 128), argsort | h16g direct compile **fails RCAS validation**; Core ML still places it, then runs 6–10 ms slower than control (170–200x segmenter estimate) | 751K §5.2 [S]. ANEForge reaches topk via bridge (M5 Pro) [S] |
| argmax | Core ML: int32-output argmax unsupported (751K); ANEForge bridge argmax works (M5 Pro); "native argmax" used in 751K Qwen run | mixed [S] |
| int32 anything | unsupported | 751K §5.2 [S]; Bryngelson §4.3 (cast to int32 rejected on M1) |
| bf16 I/O | not usable as program I/O; fp32/bf16 annotations accepted at frontend, fp16 below | Bryngelson §4.3, ch8 [S] |
| fp8 / nvfp4 / mxfp8 | not a native weight form. Native compressed forms: per-tensor/per-channel int8, int4 LUT/palettization (2–6 bit), sparse (mask). On M4-class, compressed forms stream (bandwidth ∝ bytes); zero-weight MACs skipped | Bryngelson ch7; 751K §7.5 [S]. Inkling's NVFP4/MXFP8 experts must be re-encoded (e.g. 4-bit palettized + scales) → not bit-equal → L4 |
| short conv k=4 (k_sconv/v_sconv), causal along time | depthwise/grouped conv native with static weights; **input-dependent weight (weight_proj) = dynamic-weight conv → fails above batch 1 / grouped dynamic fails** | Bryngelson §19.2; imperatormk in maderix #47 [S/unverified] |
| concat | rejected by private in-memory compiler (Orion #1) but native via Core ML/ANEForge | conflict by path [S] |
| control flow (loop passes, varloop) | static graph only; fixed-trip loops must be unrolled | Bryngelson §2.5 [S] |

## 5. Limits (GAP-ANE-04)

- **On-chip working set: 2 MiB per-operand threshold** (HAL field 0x1b8 "MemCacheSize/L2Size"; M1 2 MB measured; 751K: 2 MiB L2 per engine on M6, same rule on M4; maderix Part 4 per 751K §2.1: 2 MiB threshold, 64 banks × 16 B, weights 64 KiB resident per NE, up to 16 MiB streamed in 16 blocks — "corrects the ~32 MB" claim) [S Bryngelson §21.1; 751K §2.1, §4.5]. M5 measured 4.72 MB [S Bryngelson §12.2].
- The widely repeated **"32 MB SRAM, 30% cliff"** (maderix Part 2; Orion Table 1 + SRAM pass; ane-infer README) is an inference from a 2048→4096 matmul slowdown and is **contradicted** by the compiler-table evidence above. 751K §14 notes a benchmark tool estimating "~14 MB on-chip cache" for M4 — also not the L2.
- Tensor rank ≤ 5 (N,D,C,H,W); dims ≤ 65536 on A16/M4; matmul inner ≤ 32768; kernels K×K ≤ 16, 1×K ≤ 15, K×1 ≤ 31, max_pool ≤ 8 [S 751K Table 5-2; Bryngelson §4.1, Table 12.2].
- Last axis must be contiguous and 64-byte aligned; a singleton last axis pads to 64 B (32x memory in fp16) [S Apple Principle 1]. Min IOSurface ≈ 49 KB (pad seq to 16) on private path [S Orion #4].
- Programs per process: ~119 compiles then silent failure (maderix README; Orion #5); ~128 loaded programs per process then "GetANEFModel: must re-compile"; 127 in-flight requests per program [S Bryngelson §14.5]. Compiling own .hwx in-process and loading it sidesteps the 119 limit [S/unverified maderix #57].
- Weight size per program: no hard cap found; >2 MiB operands are tiled/streamed. Large programs: 2402-op MIL 45 s compile (#57); Whisper encoder 80 s / 1.3 GB on M4 (751K §5.9); a 16×16 conv MLComputePlan query triggered 212–229 s compile and 11.4 GiB compiler memory (751K Table 5-2 note).
- No limit on "resident" weights across programs was found; ANE reads weights from DRAM every dispatch (Bryngelson ch7) — so "fits on the ANE" means "fits the compiler", not on-chip.

## 6. IOSurface / zero-copy (GAP-ANE-05)

- Private path: all tensor I/O is IOSurface-backed (_ANEIOSurfaceObject), [1,C,1,S] fp16 layout, zero-copy CPU↔ANE [S Orion §2.1, §4.2; maderix Part 1].
- GPU↔ANE: maderix README claims "GPU↔ANE zero-copy pipeline via shared IOSurface (GPU prefill → ANE decode)" with gpu_ane_share.m / gpu_prefill_ane_decode.m, **but those files are not in the repo at HEAD d91c984** (README file tree lists them; `git ls-files` does not) [S]. So: claimed, code not available, unverified.
- Public path: `MLMultiArray(pixelBuffer:shape:)` creates an IOSurface-backed multiarray (OneComponent16Half, Float16) "that reduces the inference latency by avoiding the buffer copy to and from some compute units" [S Apple docs]. `MLPredictionOptions.outputBackings` lets the client supply output buffers [S Apple docs].
- ANE maps host buffers through its own DART (IOMMU) [S Bryngelson ch28]; the driver path (H11ANEIn) is separate from the GPU (IOGPU) — no shared fence/event between them is documented in anything I read. Bryngelson §2.2 mentions "optional wait, signal, and shared events" per procedure call; ane-infer lists signalEvents in _ANEChainingRequest. Whether an MTLSharedEvent can be signalled by ANE: **unknown**.
- Pitfalls on private multi-I/O: uniform surface sizes, alphabetical binding order, packed flat reads (Orion #2,#3,#18–#20); "IOSurface slot sizes must be strictly ascending for inputs / descending for outputs, else silent zeros" (imperatormk, maderix #47) [unverified]; and multi-input 0x1d "limitation" could not be reproduced on macOS 26.3.1/27.0.1 (M4 Air h16g, M4 mini, M5 Max) and was likely a compile-cache key collision (maderix #56) [S].
- Cross-unit handoff latency: **not measured by any source** → GAP stays open. Lower bound is the per-call floor (§3).

## 7. Numerics (GAP-ANE-06)

| Property | M4 (751K, measured on M4 control) | M1 (Bryngelson, measured) | M5 |
|---|---|---|---|
| inputs/weights/outputs | fp16 | fp16; compressed weights dequant to fp16 before multiply | fp16 |
| accumulator | **32-bit fixed point Q15.16** (LSB 2^-16, |acc| < 2^15), fixed scale (not per-layer); bias = accumulator initial value | "wide, fp32-class"; reduction of 16 384 ones bit-exact; first-stage lane groups of 4 fp16-rounded | Bryngelson: same family |
| overflow | |acc| reaches 32768 → +inf, irreversible even if later terms cancel | MAC output port saturates "just above half the fp16 ceiling" (=32768 region), interior partial overflow also fatal | Bryngelson Table: "M5 does not saturate" (as summarised by 751K §2) |
| tiny products | product discarded when exponent sum ≤ −17 (up to ~2 LSB ≈ 3e-5 lost) | denormals flushed in MAC; preserved elementwise | M5 preserves denormals in MAC |
| output rounding | half away from zero | round-half-to-even (one tie case unresolved) | one tie case rounds up |
| int8 path | int32 accumulator, overflow → inf | int8 "double mode" ~1.4–2x | — |
| elementwise path | fp16 semantics, no 32768 limit, subnormals preserved | NaN-producing forms → +0; rcp(-0)=+inf | — |
| determinism | — | bit-deterministic across reruns, recompiles, processes, batch position | — |
| sources | 751K ch8, §4.5; maderix #55 | Bryngelson ch3 (§3.2, §3.6–3.8) | Bryngelson ch3/ch12 |

Consequences: ANE results are deterministic but follow a non-IEEE accumulation → cannot match cspec (fp32/fp64 C-mode) bit-for-bit → L2 (drafter) / L4 (FAST) only. Bryngelson §14.2: on a 22-layer decoder, V-proj, O-proj and down-proj fail in fp16 on the engine (down-proj ~3% error at contraction 5632 flips greedy argmax); residual stream must be accumulated off-engine [S].

## 8. Private vs Core ML (GAP-ANE-07)

| Capability | Core ML (public) | Private (_ANEClient / e5rt / ANECCompile) | Source |
|---|---|---|---|
| force ANE | no; `.cpuAndNeuralEngine` still permits CPU; no runtime report of unit used; MLComputePlan gives per-op estimated device+cost before running | yes, dispatch unit fixed | ANEForge §1; Apple MLComputeUnits / MLComputePlan docs [S] |
| placement | Espresso E5 segmenter, per-op cost graph shortest path; ANE segment must save ≥0.25–0.375 ms | none (caller decides) | Bryngelson §5; 751K §5.2 [S] |
| custom graph | via MIL from coremltools | hand MIL text (_ANEInMemoryModelDescriptor), native netplist bridge layers (fused SDPA, topk, sort, argmax), multi-procedure programs | Orion; ANEForge §3.2; ane-infer §2 [S] |
| weight updates without recompile | recompile (or MLState for KV) | (1) weights as IOSurface inputs ("dynamic weights", maderix training_dynamic, imperatormk #47); (2) patch weight region of compiled program in place (Bryngelson §7.5); (3) unload→overwrite BLOBFILE→reload (Orion §5: 4200→494 ms) — **contradicted** by maderix m5result.md on M5: file overwrite + reload produced identical (old) output | [S] conflict |
| resident state (KV) | MLState (macOS 15+), predictions on one MLState must be serialized | output→input buffer aliasing (e5rt share_buffer) | Apple MLState docs; Bryngelson §2.6, §14.6; ANEForge §4 [S] |
| latency | 2–4x overhead on small ops | ~0.1 ms floor; doEvaluateDirect ~10% faster | maderix Part 2; ane-infer [S] |
| entitlement | none needed | none for in-memory/e5rt path; real-time path, 3D conv, stateful types, bf16 I/O, symbolic shapes gated; self-built program image rejected at load 0xe00002e2 (Bryngelson ch8) vs #57 claims own ANECCompile .hwx loads fine (compiled by Apple's library) | Bryngelson ch8; ane-infer §3/§summary; maderix #57 [S] |
| compiler flags | neuralEngineCompilerOptions string on MLModelConfiguration | only via ANECCompile flags dict; optionsPlist on in-memory descriptor is hashed but ignored | ane-infer §9; maderix #57 [S/unverified] |
| stability | supported | breaks across OS updates; ANEForge saw one symbol change (e5rt_execution_stream_submit_async on macOS 26); compiler miscompiles found by fuzzing (6 cases) | ANEForge §6 [S] |

## 9. Compile time and caching (GAP-ANE-08)

- Small kernels: compile 11–14 ms, load 1.7 ms (first load 15.6 ms), M5 [S maderix m5result.md]. ANECCompile 30–80 ms/kernel, descriptor 3 ms, load 30 ms (M4 Max) [S Orion §5.3]; cache hit skips ~11 ms/program [S Orion §4.2]; GPT-2 24 programs 1015 ms first call [S Orion §8.1]. Community: M4 Max "Compile/10 ~3.5 s" for 72-kernel training step [unverified, maderix benchmark report].
- Big graphs: 2402 MIL ops 45 s → 15 s with MemCacheStrategy=None, DisableCpAllocation, etc. (M4 h16g, macOS 26.5.2 — same OS as this machine) [S/unverified maderix #57]; time split 42% L2 memcache planning, 31% patch-shape search. Batch-scaling compile (1.9 s → 79 s → never) for trainable conv on M1 [S Bryngelson §19.5]. Combinatorial subgraph search exponential in parallel-branch width [S Bryngelson §19.5].
- Caching: content-addressed on-disk cache in aned keyed by MIL hash + weights hash + options hash (hexStringIdentifier = 3 SHA-256s) [S Orion §5.1; #57]; persists across processes as purgeable memory; `compileWithQoS:` recompiles regardless, `loadWithQoS:` reuses [S #57]. Core ML caches keyed **by process name** (new process name ⇒ recompile; Whisper on M6 >20 min) [S 751K §5.9]. Own .hwx from in-process ANECCompile can be persisted and loaded in 0.01–0.1 s, bit-identical [S/unverified #57].
- Failure modes: failed compiles in quick succession stall the shared compile service; pace ~15 s [S Bryngelson §19.4]; compiler-service crash blocks all ANE loads system-wide until aned restarts (751K defects A1/A2) [S]. MIL-text-hash collision across variants → "verifyBundleAtPath: invalid model" (maderix #56) [S].

## 10. What this means for inkling-ix modules

- ix-apple-private (PV-ANE): implement on e5rt or _ANEInMemoryModel + persisted .hwx; key every program by (MIL text, weight-file names, options) to avoid hash collisions; budget ≤ ~100 programs per process; pace compiles after failure.
- ix-hwmodel / ix-plan: ANE cost = max(compute, bytes/67GB/s[E for M4 Max: unknown]) + 0.1–0.4 ms floor; never place a decode layer visit on ANE unless ≥ several layers fused; prefill only for chunks ≥128 tokens.
- ix-numerics: model ANE as Q15.16 accumulate, 32768 overflow, half-away rounding, product-drop rule, LUT activations — enough to build an emulator for L4 error budgets; never claim L0/L1.
- ix-interp: lens heads (2304×201024 unembed) on ANE require chunking the vocab axis (≤32768 inner/≤65536 dim) and fp16 logits (softcap 30 via LUT tanh) — fine for ranking-level lens views, not for exact KL numbers.

## 11. Open after this pass (need [M] on this machine)

All of GAP-ANE-01/02/05/06/08 "Done when" criteria require measurements on M4 Max (h16g): shape sweep at 2304×1152 / 2304×3072 × batch 1..512 (fp16 + W8A8), call-latency distribution for both API paths, ANE weight-read GB/s on M4 Max (vs 67 GB/s base M4), IOSurface GPU↔ANE handoff, Q15.16 confirmation (sum 16384+16384 → inf test), compile time for 1/6/24-layer Inkling-shaped graphs.

## 12. Search limits

- arXiv HTML for 2606.22283 is 303 pages; I read by targeted section (TOC + rg), not cover to cover. Many inline numbers inside MathML were dropped by my HTML→text conversion (e.g. the exact saturation constant in §3.7); where that happened I relied on the surrounding text and 751K's measurements.
- Substack tables are images; only prose numbers extracted. Part 4 of maderix (cited by 751K) was not opened directly (URL not found in Part 1–3 pages); its claims are cited second-hand via 751K §2.1 and issue #55.
- maderix/ANE has no wiki. mweinbach/ane is a stale fork. Apple docs pages are JS-rendered; I used the documentation JSON endpoints (summaries only, not full discussion sections).
