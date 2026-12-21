# gpu-cpu-hw research notes (M4 Max GPU + CPU/SME)

Source family: gpu-cpu-hw. Written 2026-12-21. Tags: [M] measured on this Mac (read-only queries, no benchmarks), [S] primary source read, [E] estimate, [unverified] third-party claim not reproduced here.
Scratch copies of downloaded PDFs/text: /private/tmp/claude-501/s/418748911588/scratchpad/hw/ (fst.txt, msl.txt, arx/*.txt, probe/).

## 0. Local facts measured here [M] (read-only device/sysctl queries, no load)
Probe: /private/tmp/claude-501/s/418748911588/scratchpad/hw/probe/dev.swift (MTLDevice property dump) + sysctl.
- MTLDevice.name "Apple M4 Max", architecture.name **applegpu_g16s** [M].
- supportsFamily: apple9=true, apple10=false, metal3=true, metal4=true [M].
- recommendedMaxWorkingSetSize = **55,662,788,608 B = 51.84 GiB = 81.0% of 64 GiB** [M] (not 75%).
- maxBufferLength = **41,747,087,360 B = 38.88 GiB** per buffer [M].
- maxThreadgroupMemoryLength = 32768 B; maxThreadsPerThreadgroup = 1024 [M].
- sysctl: hw.memsize 68719476736; perflevel0 12 cores, L2 16 MiB, cpusperl2=6 (=> two P-clusters of 6); perflevel1 4 cores, L2 4 MiB; FEAT_SME=1, FEAT_SME2=1, sme_max_svl_b=64 (SVL 512 bit), FEAT_SME_F64F64=1, FEAT_SME_I16I64=1, SME_B16F32=1, SME_F16F32=1, SME_I8I32=1, FEAT_BF16=1, **FEAT_EBF16=0**; iogpu.wired_limit_mb=0; macOS 26.5.2 (25F84) [M].
- Toolchain: Xcode 26.6 (17F113), Metal FE 32023.883. `xcrun metal -std=metal4.1` => "invalid value 'metal4.1'"; `-std=metal4.0` OK; `-fmetal-math-mode=safe -fmetal-math-fp32-functions=precise` accepted [M].
- Local SDK has MetalPerformancePrimitives headers (MPPTensorOpsMatMul2d.h, Convolution2d); matmul2d dtype comment lists bfloat rows and int4b/uint4b rows, **no fp8/fp4 rows**; MPPTensorOpsAvailability.h gates on deployment target >= 26.2 [S local header: $SDK/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Headers].

## 1. Apple Metal Feature Set Tables (dated October 23, 2026) [S]
URL: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf (text: scratch fst.txt)
- M4-series = **Apple9**, Metal 3 & 4 (fst.txt:24). M3 = Apple9, M5 = Apple10, M6 = Apple11.
- SIMD-scoped matrix multiply: Apple7+ (fst:104). MTLDataType.bfloat scalar/vector: Apple6+ (fst:149). Tensors, ML encoding, argument tables, command allocators, command barriers: Metal 4, Apple7+ (fst:160-173). Residency sets Apple6+ (fst:155). Binary archives Apple3+.
- **FP32 denormalized numbers: Apple11 only** (fst:195) => on M4 (Apple9) fp32 denormals are NOT supported (flushed). 
- **Compute shader forward progress guarantees: Apple11 only** (fst:193) => no forward-progress guarantee on M4: inter-threadgroup spin-wait / persistent-kernel schemes can deadlock.
- Acquire/release memory-ordering atomics: Apple7+ (fst:187).
- Max threads per threadgroup 1024; **max total threadgroup memory 32 KB** (Apple4..Apple11 all 32 KB) (fst:269-272); TG memory length alignment 16 B (fst:281); setBytes inline max 4 KB (fst:266); 31 buffer args.
- No occupancy rules / register-file size published (not in tables).

## 2. Metal Shading Language Specification v4.1 (dated 2026-06-04) [S]
URL: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (text: scratch msl.txt)
- §1.6.3 (msl:595-694): `-fmetal-math-mode=<fast|relaxed|safe>` **default fast** (no NaN, no INF, no signed zero, reciprocal, reassociation, contract fast). `-fmetal-math-fp32-functions=<fast|precise>` **default fast**. safe sets FP contract "on" (contraction *within* a statement still allowed); `-ffp-contract=off` or `#pragma METAL fp contract(off)` to disable. `-fno-fast-math` = precise functions + safe mode. `#pragma METAL fp math_mode(...)` per scope. Metal 4.1 adds `-fmetal-rtz-fp-conversion` (float->float conversions RTZ instead of RTNE).
- §8.1 (msl:17444): with fast math, NaN/INF handling undefined; **denormals of fp32/half/bf16 arithmetic "may be flushed to zero"**. §8.5: in FTZ mode the **sign of a flushed zero is undefined**.
- §8.2 (msl:17455): **"Either round ties to even or round toward zero rounding mode may be supported"** for fp32/half/bf16 ops. (Spec does not promise RNE.)
- §8.4 Table 8.1 (precise): + - * / correctly rounded; fma, sqrt, rsqrt correctly rounded; exp/exp2/log <=4 ulp; tanh <=5 ulp; pow <=16 ulp.
- Table 8.2 (fast, default): 1/x <=1 ulp and x/y <=2.5 ulp only for |y| in [2^-126, 2^126]; exp(x) <= 3+floor(|2x|) ulp; rsqrt <=2 ulp; sqrt = x*rsqrt(x); **tanh(x) implemented as (t-1)/(t+1), t=exp(2x)**; log abs error bounds; pow = exp2(y*log2 x).
- Table 8.4/8.5 bf16: + - * / correctly rounded (fast: 1/x, x/y <=0.6 ulp). §8.6: float->half/bfloat conversion RNE; half/bfloat->float lossless; fast math does not change conversion accuracy.
- §2.4 (msl:1606-1620): simdgroup_matrix T in {half, bfloat (MSL 3.1+), float}, 8x8 only; **element-to-thread mapping unspecified**. §6.8.2: documented simdgroup_multiply_accumulate signature uses one T for a,b,c,d; nothing about accumulation order/precision. §6.8 (msl:9987) Apple recommends tensors+MPP instead of simdgroup matrix.
- §6.9 simd_sum (msl:10526): "sum of input values across all active threads"; **reduction order unspecified**.
- §7 MPP (msl:16555-16800): matmul2d_descriptor(M,N,K, transpose_left/right, **relaxed_precision=false** (may truncate mantissa before multiply), mode multiply|multiply_accumulate). Table 7.3 dtype rows: Metal 4 (half/char/float combos), **OS 26.1 bfloat rows**, OS 26.4 uchar/int4b/uint4b rows, **Metal 4.1 int2b and fp8 e4m3/e5m2, fp4 e2m1 rows**. Spec says nothing about acceleration, accumulator width, or which unit runs it.

## 3. Rigel: Reverse-Engineering the Metal 4.1 Tensor Compute Path on the Apple M4 Max GPU (arXiv 2606.12765, Jun 2026) [S]
URL: https://arxiv.org/pdf/2606.12765 ; code https://github.com/Murai-Labs/rigel . Device: M4 Max 40-core GPU, 64 GB, Mac Studio, macOS 27.0 beta.
- fp16 matmul2d tiled peak **14.8 TFLOP/s at 2048^3** (~46% of their ~32 TFLOP/s scalar fp16 ALU roofline); 1024^3 ~12.7; 512^3 bimodal 4.65 vs 6.5 TFLOP/s from **GPU clock-state** (short kernels land in low P-state).
- MPP beats simdgroup_matrix by only **1.05-1.21x**; beats naive tiled GEMM 2.9-5.5x. Conclusion: matmul2d runs on shader cores via simdgroup-matrix/FP32-ALU path, **no dedicated matrix unit on M4**, no ANE routing evidence. GPU rail ~42 W sustained, 100% active residency.
- **fp8 (E4M3) matmul2d emulated**: 0.87/0.93/0.94x fp16 at 512/1024/2048. fp8/fp4 grids OCP-exact; E4M3 saturates to +-448 (even +inf input), E5M2 overflows to inf.
- matmul2d accumulator **>= fp32** (448 + 127*0.0625 exact).
- cooperative_tensor layout recovered: 8x8 base fragment, lane owns two vertically adjacent rows of one column per 8x8 tile; same swizzle for A/B/C.
- Hidden constraints: tensor_inline inner stride must be **128-byte aligned** (K multiple of 128 for fp8, 64 for half, 32 for float); tensor_inline slice() does not offset reads (only tile (0,0) correct); tensors gated on HAVE_TENSOR and deployment target >= 26.2.
- **Metal 4.1 needs Xcode 27 + macOS 27.0; a 4.1 binary refuses to load on macOS 26.5** (contradicts spec's "Xcode 26.1+"). Consistent with our [M] toolchain rejecting -std=metal4.1.
- Epilogue fusion (bias+GELU on cooperative tensor) +6.5-12.9%; their scalar FlashAttention 9x slower than decomposed, simdgroup-matrix FA variants 3.6-5x slower (research-grade kernels).

## 4. bf16 on Apple9 GPU
- [S] MSL 2.4: simdgroup_bfloat8x8 exists since MSL 3.1. Feature tables: bfloat type Apple6+. MPP bfloat rows need OS 26.1 (we have 26.5).
- [S] Andersen, "Strassen-Winograd Matrix Multiplies and Apple Silicon" (arXiv 2612.03052, https://arxiv.org/pdf/2612.03052): M4 Pro GPU listed "7.7 TF FP16/BF16, 273 GB/s"; Table 8 M4 Pro 4096^3: MLX steel FP16 8011 vs MLX steel BF16 7839 eGFLOP/s, MPSGraph BF16 7962 => bf16 GEMM within ~2% of fp16 on M4 Pro. Notes MPSMatrixMultiplication has no BF16.
- [unverified] deepsweet/metal-fp32-bf16-fp16 README (https://github.com/deepsweet/metal-fp32-bf16-fp16): scalar ALU benchmark; M1/M2 bf16 == fp32 time (emulated), fp16 ~1.65x faster; **M4 (10c) FP32 1558.8 / BF16 1404.4 / FP16 1433.6 GFLOPS; M4 Pro FP32 3121.8 / BF16 2805.1 / FP16 2869.2** => on Apple9 bf16 ~= fp16 and fp16 NOT faster than fp32 for scalar FMA. (Scalar ALU, not simdgroup matrix.)
- [unverified] saurabhghatnekar/metal-megakernel issue #4 (https://github.com/saurabhghatnekar/metal-megakernel/issues/4): says Apple8 lacks HW bfloat ALU, Apple9 adds native bfloat; also claims **on Inkling 2 Mini (48 visits), fp32 simdgroup_float8x8 summation reordering broke exact speculative decoding in 2/16 speccheck runs**.
- [unverified] v-code01/silent-fp16 (https://github.com/v-code01/silent-fp16), measured on base M4: all-half simdgroup_matrix kernel **accumulates in fp16** (ones staircase plateaus at 2048 for K>=2048; ~5 effective mantissa bits at K=65536); declaring simdgroup_matrix<float> accumulator gives fp32; mx.matmul uses fp32.
- Status: bf16 MMA native-vs-emulated on M4 Max simdgroup_matrix is still not directly measured by any source; all evidence points to near fp16 parity on Apple9 [E].

## 5. Bandwidth / SLC
- Apple spec 546 GB/s (already in spec, [S]).
- [S] Hübner et al., "Apple vs. Oranges" (arXiv 2502.05317, https://arxiv.org/pdf/2502.05317): Metal STREAM, **base M4 only**: GPU 100 GB/s, CPU 103 GB/s vs 120 GB/s theoretical (~85%). No M4 Max data.
- [unverified] ChimdinduDenalexOrakwue/exact-decode-kernels README: M4 Max 40c, **STREAM copy 385.5 GB/s** with 128 MiB SLC flush; read-dominant GEMV hit 394.8 GB/s.
- [unverified] chipontix/kv-cache-bench README: M4 Max 40c MBP, **512 MiB streaming read 442.6 GB/s**.
- [unverified] Bakalala/metal-arena (base M4 16 GB): measured DRAM 111 GB/s (spec 120), fp16 matmul 3.72 TFLOP/s, fp32 3.30; RMSNorm 1-token per-call 2.0-2.8 us queued, 191-530 us isolated launch+wait.
- SLC: no primary die-shot/TechInsights analysis for M4 Max found (TechInsights FCD-2405-808 covers base M4, paywalled, not read). Spec DBs say 48 MB [unverified]. soohamurai.com pointer-chase post (https://soohamurai.com/2026/01/31/Measuring-Cache-Hierarchy-on-Apple-M4/) measures CPU L1/L2 only (claims 10P+4E M4 Max, i.e. binned part) - no SLC number.
- [S] Demystifying SME (arXiv 2512.21473) on M4 Pro: SME loads 900 GB/s (4-reg groups) in-L2, ~230 GB/s beyond L2, 145 GB/s beyond 16 MB.

## 6. Watchdog / command-buffer errors
- [S] Apple doc MTLCommandBufferError.Code.timeout (https://developer.apple.com/documentation/metal/mtlcommandbuffererror-swift.struct/code/timeout): system terminated CB because commands ran longer than the system allows OR CB timed out waiting on an event. accessRevoked: device access revoked after too many timeouts/hangs. No numeric limit published.
- [S] ml-explore/mlx #3267 (https://github.com/ml-explore/mlx/issues/3267): `kIOGPUCommandBufferCallbackErrorImpactingInteractivity` kills long GPU work **when display is active** (M2 Pro, macOS 26.2/26.3.1, ops ~1.2 s each); display off (lid closed + caffeinate -s) => no kill. MLX maintainer (zcbenz) suggests env **AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1**; reporter says it fully resolved; maintainer: OS-controlled, won't fix. MLX_MAX_OPS_PER_BUFFER=1 did not help.
- [S] JuliaGPU/Metal.jl PR #1098 (https://github.com/JuliaGPU/Metal.jl/pull/1098): GPU **aborts event waits longer than ~5 s** (M1: 5 s passes, 6 s aborts) with kIOGPUCommandBufferCallbackErrorTimeout; an enqueued-but-uncommitted blocker CB can be held 70 s safely.
- [S] jundot/omlx #3706 (https://github.com/jundot/omlx/issues/3706): macOS 27 + a second Metal-heavy process actively submitting => 106 kIOGPUCommandBufferCallbackErrorTimeout faults (M3 Ultra), then "SubmissionsIgnored" state the process cannot recover from (fix: exit and restart). 0 faults on macOS 26 or solo.
- M4 Max limit with display on/off: unknown; must be measured (P-WD).

## 7. Dispatch / barrier latency (no M4 Max primary data)
- [unverified, M1 Pro] sady4850/metal-cost-probe README: dispatch 2.4 us (rw kernel) / 1.7 us empty on GPU; encode 0.17 us serial, 0.37 us concurrent+barrier; commit->complete 2.65 us/dispatch serial, 3.24 concurrent; small dependent passes ~3 us each; TG barrier 31 cycles; GPU lowers clock under light load. Chip is M1 Pro (results/m1-pro-16c), not ours.
- [unverified, base M4] metal-arena: ~2-3 us per queued tiny kernel.

## 8. objc2-metal coverage of Metal 4 [S]
- crates.io: objc2-metal newest/max = **0.3.2**, crate updated 2025-10-04 (https://crates.io/api/v1/crates/objc2-metal).
- docs.rs 0.3.2 all items (https://docs.rs/objc2-metal/0.3.2/objc2_metal/all.html): MTL4CommandQueue, MTL4CommandBuffer, MTL4CommandAllocator, MTL4ArgumentTable(+Descriptor), MTL4ComputeCommandEncoder, MTL4Compiler/CompilerTask, MTL4Archive, MTL4BinaryFunction, MTL4CounterHeap, MTL4CommitFeedback, MTL4MachineLearningCommandEncoder/PipelineState, MTL4PipelineDataSetSerializer, MTLResidencySet(+Descriptor), MTLBinaryArchive, MTLTensor/Descriptor/Extents/DataType, MTLSharedEvent, MTLLogState, MTLFunctionLog.
- MTLDevice trait has newMTL4CommandQueue(+WithDescriptor_error), newCommandAllocator, newArgumentTableWithDescriptor_error, newCompilerWithDescriptor_error, newResidencySetWithDescriptor_error, newTensorWithDescriptor_error, newCounterHeapWithDescriptor_error, newBinaryArchiveWithDescriptor_error, newLogStateWithDescriptor_error, recommendedMaxWorkingSetSize, newBufferWithBytesNoCopy_length_options_deallocator.
- MTL4CommandQueue methods: commit_count(_options), add/removeResidencySet(s), signalEvent_value / waitForEvent_value, sparse mapping ops. MTL4ComputeCommandEncoder: setArgumentTable, setComputePipelineState, dispatchThreadgroups*, setThreadgroupMemoryLength_atIndex, copyFromTensor..., writeTimestampWithGranularity_intoHeap_atIndex, barrier stages.
- Gaps: **MTLTensorDataType in 0.3.2 = None/Float32/Float16/BFloat16/Int8/Int16/Int32/UInt8/UInt16/UInt32 only** (no int4/uint4 added in OS 26.4 SDK). Git main has "Update to Xcode 27.0 beta 1" (2026-09-05) and "Mark MTLTensorDescriptor consumers as unsafe (#870)" (2026-10-11) **unreleased** (gh api repos/madsmtm/objc2/commits?path=framework-crates/objc2-metal). translation-config.toml marks most of Metal unsafe-by-default (bounds not checked internally). Compile probe not done.
- [S] Apple "Understanding the Metal 4 core API" (https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api): MTL4 command buffers are reusable and **do not retain resources**; **"In Metal 4, the framework considers all resources untracked"** - app must add barriers; bindings only via argument tables; residency sets attach to queue or CB; allocator must not be reset until GPU done.

## 9. SME / SME2 on M4
- [S] Remke & Breuer, "Hello SME!" (arXiv 2409.18779, https://arxiv.org/pdf/2409.18779), base M4 (iPad, 4P+6E): Table I single P-core: SME FMOPA FP32 **2009 GFLOPS**, BFMOPA BF16->FP32 **2010**, FMOPA FP16->FP32 **2010**, SMOPA I8->I32 **4017 GOPS**, FP64 503; E-core SME 357 (FP32), 715 (I8). Neon FMLA FP32 one P-core 113, 10 threads 656 GFLOPS. FMOPA FP32 4-cycle latency (need >=4 independent ZA tiles). **Two SME units** (one per cluster): 1-4 threads stay ~2010 (slightly drops to 1983), 5th thread (E-cluster) => 2338. ZA load/store best via vector-register staging.
- [S] Deng et al., "Demystifying ARM SME..." (arXiv 2512.21473), M4 Pro: one SME unit per cluster (2 P-cluster units + 1 E-cluster unit); per-P-unit ~2006 GFLOPS fp16/bf16/fp32, I8 4010 GOPS with 4 ZA tiles; two threads on different clusters => 8020, peak 8375 GOPS int8, 4195 fp; threads in same cluster contend. SME loads: 1 reg 230 GB/s, 2 regs 625, 4 regs 900 GB/s (in L2), drop to ~230 beyond L2, 145 GB/s beyond 16 MB. **CPU core and SME unit touching the same memory => severe pipeline stalls**; allocate SME buffers on dedicated heap.
- [S] Chen & Chen, "SMEPilot" (arXiv 2606.16332), M4 Pro: two SME workers 2.92 TFLOP/s fp16, 8 CPU workers 1.85, together 4.27 (compute ~additive); **read bandwidth not additive**: CPU 247 GB/s, SME 224 GB/s, mixed no higher. SME 4.10x slower than CPU cores on a fastexp nonlinear kernel.
- [S] KernelShift (arXiv 2611.29590): agents on Apple M4: exposing streaming SVE lowered Speedup@40 (0.141 Neon-only -> 0.059), full SME2 0.085; ZA code rarely correct. Not a HW fact; a dev-cost signal.
- [S] tzakharko/m4-sme-exploration report 01: SME only in streaming mode (smstart/smstop); M4 supports SME2 + subset of SVE only in streaming mode, **no non-streaming SVE**; SVL 512 bit; ZA 64x64 bytes.
- [S] llama.cpp #26547 (https://github.com/ggml-org/llama.cpp/issues/26547), M4 Max: KleidiAI hardcodes SME unit count {"M4 Max": 2, "M4 Pro": 2, "M4": 1}; decode (ne11<128) silently falls back to NEON when threads > cap; prefill goes hybrid. KleidiAI collaborator confirms intended. FEAT_SVE absent on M4 Max.
- Streaming-mode entry/exit cost: only [unverified] community numbers (search summaries cite ~10-40 cycles, ~29 ns per session from EEmicroGPT/oxiblas repos; not opened). No primary measurement.
- M4 Max inference [E]: 2 P-clusters (cpusperl2=6, 12 P [M]) + 1 E-cluster => 3 SME units [E], ~2.0 TFLOPS fp32/bf16->fp32 per P unit [E from M4/M4 Pro], ~4.0 TFLOPS P total, ~8 TOPS int8 [E]. Bandwidth ceiling per SMEPilot ~224 GB/s on M4 Pro; M4 Max unknown.

## 10. Co-execution / thermals
- SMEPilot (above): CPU+SME share memory BW (M4 Pro). Rigel: GPU ~42 W sustained matmul. No source measures GPU+CPU+ANE slowdown matrix or GPU clock drop under CPU load on M4 Max. Open.

## Searches that returned nothing primary
Chips and Cheese M4 GPU article: none found. M4 Max SLC die-shot: none. M4 Max GPU watchdog numeric limit: none. smstart/smstop primary measurement: none. simd_sum order documentation: none (spec silent).
