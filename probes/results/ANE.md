# ANE — light Core ML / AppleNeuralEngine exploration (GAP-ANE-01/02/03/04/07/08)

Machine: Mac16,6 Apple M4 Max, macOS 26.5.2 (25F84), Xcode 26.6 [M].
Light exploration only: no 1000-run sweeps, no long CPU stress; one ~1.6 s ANE matmul loop was used to
confirm the ANE energy channel. All temp venvs/models lived in a temporary folder.

The raw dumps are no longer in the repository: nothing in the engine used them. The programs in `probes/prv` write them again.

## Tooling availability [M]
- `python3.12` (`/opt/homebrew/bin/python3.12`): numpy 2.3.3, **no** torch/coremltools initially.
- `python3.13` (`/Users/umang/.local/bin/python3.13`): no numpy/torch/coremltools.
- `python3.14` (`/opt/homebrew/bin/python3.14`): no numpy/torch/coremltools.
- Created temp venv with python3.12 and `pip install coremltools` → **coremltools 9.0**, numpy 2.5.5 [M].
- Xcode toolchain has `xcrun coremlcompiler` and `xcrun coremlc`
  (`/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/`) [M].
- Probe scripts: `probes/prv/ane_probe.py`, `probes/prv/compute_plan.m`,
  `probes/prv/ane_deviceinfo_probe.m`, `probes/prv/ioreport_energy.c`.
- Raw outputs: `probes/results/private/ANE.raw.txt`, `ANE.deviceinfo.txt`,
  `IOReport.energy_idle.txt`, `IOReport.energy_ane_load.txt`.

## _ANEDeviceInfo read-only query [M]
`probes/prv/ane_deviceinfo_probe.m` (dlopen AppleNeuralEngine + class methods only; no daemon/model calls):
- `hasANE = YES`, `numANEs = 1`, `numANECores = 16`
- `aneArchitectureType = h16g`, `aneBoardType = 272`, `aneSubType = h16`,
  `aneSubTypeAndVariant = h16c`, `aneSubTypeVariant = g`
- `productName = macOS`, `buildVersion = 25F84`
- `isInternalBuild = NO`, `isVirtualMachine = NO`, `isExcessivePowerDrainWhenIdle = NO`,
  `precompiledModelChecksDisabled = NO`

## Core ML matmul pipeline and routing [M]
Built MIL matmul programs with `mb.matmul(x, W_const)`, `convert_to="mlprogram"`,
`compute_precision=FLOAT16`, `minimum_deployment_target=macOS15`, saved `.mlpackage`, compiled/loaded via
Core ML. coremltools warns that fp16 I/O is unsupported for this target/spec and inserts fp32↔fp16 casts at
the boundaries; the `ios18.matmul` itself is fp16. Compute plan inspected with public `MLComputePlan`
(`compute_plan.m`) [M].

### Compute-unit routing (`K=2304, N=1152` unless noted)
| M (rows) | ALL | CPU_AND_NE | CPU_ONLY |
|---:|---|---|---|
| 1 | matmul preferred **CPU** (cost 0.996) | CPU | CPU |
| 2, 4, 8, 16, 32, 64 | matmul preferred **CPU** | CPU | CPU |
| 128 | matmul preferred **ANE** (cost 0.700) | ANE | CPU |
| 2304 (K=1152,N=1152) | matmul preferred **ANE** (cost 0.431) | ANE | CPU |
| 2304 (K=3072,N=3072) | matmul preferred **ANE** (cost 0.669) | ANE | CPU |
| 1 (K=2304,N=3072) | matmul preferred **CPU** (cost 0.998) | CPU | CPU |

For M≥128 the supported set is `[CPU,GPU,ANE]` under ALL, `[CPU,ANE]` under CPU_AND_NE; under CPU_ONLY it
is `[CPU]`. Conclusion: on this build, **Core ML routes this single-matmul graph to the ANE only when the
matmul row count M is ≥128; decode-like M=1 matmuls are routed to CPU** [M].

## Timing (Core ML `MLModel.predict`, p50 unless noted) [M]
| Graph (B×M×K→N) | GFLOP/run | ALL | CPU_AND_NE | CPU_ONLY | Load (ALL) |
|---|---:|---:|---:|---:|---:|
| 1×64×64→64 | 0.0005 | 0.052 ms | 0.044 ms | 0.045 ms | 47.6 ms |
| 1×2304×1152→1152 | 6.12 | **1.153 ms** (5.3 TFLOPS) | 1.224 ms | 1.481 ms | 152.5 ms |
| 1×2304×3072→3072 | 43.5 | **6.862 ms** (6.34 TFLOPS) | 6.556 ms (6.64 TFLOPS) | 7.510 ms (5.79 TFLOPS) | 585.4 ms |
| 1×1×2304→1152 | 0.0053 | 0.038 ms | 0.043 ms | 0.039 ms | 107.4 ms |
| 1×1×2304→3072 | 0.0142 | 0.136 ms | 0.134 ms | 0.138 ms | 229.6 ms |
| 1×64×2304→1152 | 0.34 | 0.141 ms | — | 0.137 ms | — |
| 1×128×2304→1152 | 0.68 | 0.202 ms | — | 0.209 ms | — |

- Peak observed in this light probe: **~6.3–6.6 TFLOPS fp16** for a single 2304×3072 matmul via Core ML
  (ALL/CPU_AND_NE). This is not a full shape/dtype sweep and does not separate matmul from cast overhead.
- M=1 decode-shaped matmuls are CPU-preferred and take 0.038–0.136 ms (not ANE).
- Tiny-graph latency 0.044–0.052 ms is dominated by Python/CoreML dispatch overhead; not an isolated ANE
  submit→complete measurement.
- Load/compile time grows with model: 55–152 ms for 1×2304×1152, 70–585 ms for 1×2304×3072;
  ANE compile is the slow path (~0.57 s for the 43.5 GFLOP graph vs 70 ms CPU-only) [M].
- Repeated load of the same 1×2304×3072 `.mlpackage` in one process: 1691 ms then 1573 ms; cache dir
  `~/Library/Caches/com.apple.e5rt.e5bundlecache` exists, but no dramatic repeat-load speedup was observed
  in this test [M]. Cross-run compiled-model reuse needs a dedicated test.

### ANE energy confirmation [M]
`1×2304×1152` model under `ComputeUnit.ALL`: 1331 predicts in 1.601 s (1.203 ms/predict).
Concurrent 1000 ms `Energy Model` delta (IOReport, no sudo):
- **ANE = 4171 mJ**, CPU Energy = 2282 mJ, GPU = 156 mJ, DRAM = 1408 mJ,
  GPU Energy (nJ channel) = 156,242,588 nJ.
- This confirms the ANE was actually used (the ANE energy channel is normally 0 at idle) [M].
- Rough derived energy per 6.12 GFLOP matmul: ~5.0 mJ/predict (~1.2 mJ/GFLOP) [E derived from the
  1 s window and ~831 predicts/s; not a controlled joules/token measurement].

## Private API capability comparison (GAP-ANE-07) [S inventory, M device info]
Sources: `probes/results/private/AppleNeuralEngine.txt`, `ANECompiler.txt`, `Espresso.txt`;
spec/08-apple-private.md.

| Capability | Public Core ML | Private AppleNeuralEngine / ANECompiler / Espresso e5rt |
|---|---|---|
| Compile MIL graph | `ct.convert` + Core ML compile / `coremlcompiler` | `_ANECCompile`, `_ANECCompileOnline`, `_ANECCompileOffline`, `_ANECCompileJIT`, `_ANECCreateModelDictionary`, layer-desc initializers (`_ANECMatrixMultLayerDescInitialize`, `_ANECSoftmaxLayerDescInitialize`, …); `e5rt_e5_compiler_create/compile/compile_from_ir_program` |
| Load/evaluate model | `MLModel.predict`, compute units | `_ANEClient` `loadModel`/`evaluateWithModel`, `_ANEInMemoryModel` `compileWithQoS`/`loadWithQoS`/`evaluateWithQoS`; `e5rt_execution_stream` (52 symbols), `e5rt_program_library`, `e5rt_program_function` |
| In-memory model / MIL | Core ML compiles to .mlmodelc; limited in-memory control | `_ANEInMemoryModelDescriptor` + `_ANEInMemoryModel` (`isMILModel`, `modelAttributes`, `saveModelFiles`), `_ANEModel`, `_ANEProcedureData` |
| IOSurface / Metal buffer aliasing | Core ML opaque; IOSurface not exposed directly | `_ANEIOSurfaceObject`, `_ANEIOSurfaceOutputSets`, `_ANEProgramIOSurfacesMapper`, `mapIOSurfacesWithModel`; `EspressoANEIOSurface`; `e5rt_buffer_object_create_from_iosurface` / `_from_mtlbuffer`; `e5rt_compute_gpu_device_retain_from_mtl_device` |
| Cross-unit sync | not exposed | `_ANESharedEvents`, `_ANESharedSignalEvent`, `_ANESharedWaitEvent`, `_ANERequest` sharedEvents/transactionHandle, `_ANEChainingRequest`; `e5rt_async_event_create_from_iosurface_shared_event`, `e5rt_async_event_sync_wait` |
| Weight updates without recompile | not exposed | `_ANECGetMutableWeight`, `_ANECGetMutableWeightInfo`, `_ANECGetMutableOperationInfo`, `_ANECGetMutableOperationInfoSize`, `_ANECGetMutableProcedureInfoSize`, `_ANECValidateMutableProcedureInfo` (symbols present; behaviour not tested) |
| Chaining / multi-procedure | not exposed | `_ANEChainingRequest`, `_ANEClient prepareChainingWithModel`, `_ANEServicesProgramChainingPrepare/SetActiveProcedure`, `loopbackInputSymbolIndex`/`loopbackOutputSymbolIndex` |
| Real-time / QoS | not exposed | `beginRealTimeTask`/`endRealTimeTask`, `loadRealTimeModel`, `evaluateRealTimeWithModel`, `_ANEQoSMapper` |
| Performance stats/analytics | limited | `_ANEPerformanceStats`, `perfStatsMask`, `_ANEPerformanceStatsIOSurface`, `_ANECompilerAnalytics`/`EspressoProfilingNetworkANEInfo`; e5rt `enable_profiling` option |
| Compiler options | fixed by Core ML | `_ANECCreateCompilerOptionDictionary`, `_ANECCreateCompilerOptionsCFString`, e5rt `custom_ane_compiler_options`, `force_bnns_graph`, `compute_device_types_mask`, cache bundle location |
| Op support hints | MIL op set | ANECompiler exports validators/descs for Conv, MatrixMult, Linear, Softmax, LayerNorm, InstanceNorm, L2Norm, LRN, MinMaxNorm, Reduction, Gather, TopK, Sort, NMS, SDPA, ElementWise/ScaledElementWise, Neuron, Pool, Pad, Reshape, Transpose, Flatten, Tile, Concat, Resize/CropResize, SpaceToBatch/Channel, PixelShuffle/Unshuffle, GOC/DynamicGOC, DynamicSlice, RingBufferWriter, Random, Dropout, AffineTransform, ArgMinMax, Broadcast, CrossProduct, GlobalArgMinMax, InputView, Shape, ResizeAs (RMSNorm/tanh/sigmoid not explicit desc names; likely mapped to Norm/Neuron/ElementWise — needs compile test) |

Private track remains behind `private-apple` per spec/08; only read-only `_ANEDeviceInfo` queries were made here.
The capability table is symbol-level [S]; no private compile/evaluate call was made.

## Full fp16 matmul sweep (GAP-ANE-01) [M]

Probe: `probes/npu/ane_sweep.py` + `probes/npu/ane_run.swift` (Swift Core ML runner, 5 warmup,
p50/p99 over 20-300 runs per shape). Raw CSV: `probes/results/ANE-sweep.txt`. Core ML inserts fp32↔fp16
casts at the I/O boundary because MIL fp16 I/O is not supported by coremltools for this target; the matmul
itself is fp16 and the plan reports `ios18.matmul` preferred=ANE for the large shapes. Routing from
`MLComputePlan` (`probes/prv/compute_plan.m`).

| Shape M×K→N | Preferred (ALL) | ALL p50 | ALL TFLOPS | CPU_ONLY p50 | CPU_ONLY TFLOPS |
|---|---|---:|---:|---:|---:|
| 1×2304→1152 | CPU | 41.0 µs | 0.13 | 47.0 µs | 0.11 |
| 64×2304→1152 | CPU | 132 µs | 2.57 | 131 µs | 2.59 |
| 128×2304→1152 | ANE | 194 µs | 3.50 | 192 µs | 3.54 |
| 512×2304→1152 | ANE | 555 µs | 4.90 | 502 µs | 5.41 |
| 2304×2304→1152 | ANE | 1865 µs | 6.56 | 2058 µs | 5.94 |
| 1×2304→3072 | CPU | 140 µs | 0.10 | 139 µs | 0.10 |
| 64×2304→3072 | ANE | 245 µs | 3.70 | 204 µs | 4.44 |
| 128×2304→3072 | ANE | 265 µs | 6.84 | 333 µs | 5.44 |
| 512×2304→3072 | ANE | 927 µs | 7.82 | 1131 µs | 6.41 |
| 2304×2304→3072 | ANE | 3301 µs | **9.88** | 5055 µs | 6.45 |
| 128×2304→2304 | ANE | 235 µs | 5.78 | 282 µs | 4.82 |
| 512×2304→2304 | ANE | 786 µs | 6.92 | 872 µs | 6.23 |
| 2304×2304→2304 | ANE | 2784 µs | 8.79 | 3872 µs | 6.32 |
| 128×1152→2304 | ANE | 172 µs | 3.95 | 182 µs | 3.73 |
| 512×1152→2304 | ANE | 348 µs | 7.81 | 487 µs | 5.58 |
| 2304×1152→2304 | ANE | 1273 µs | **9.61** | 2012 µs | 6.08 |
| 128×3072→2304 | ANE | 273 µs | 6.64 | 345 µs | 5.25 |
| 512×3072→2304 | ANE | 1222 µs | 5.93 | 1137 µs | 6.37 |
| 2304×3072→2304 | ANE | 4544 µs | 7.18 | 5107 µs | 6.39 |
| 128×2304→128 (router) | CPU | 64 µs | 1.18 | 61 µs | 1.24 |
| 512×2304→128 | CPU | 168 µs | 1.80 | 166 µs | 1.82 |
| 2304×2304→128 | ANE | 996 µs | 1.36 | 555 µs | 2.45 |

- **Peak measured ANE fp16 matmul: 9.88 TFLOPS** (2304×2304×3072, p50 3.301 ms), 9.61 TFLOPS for
  2304×1152×2304. This is ~66% of the GPU simdgroup peak (~15 TFLOPS) but with far higher dispatch latency.
- Routing thresholds: M≤64 at K=2304,N=1152 is CPU; M=64 at K=2304,N=3072 is ANE; at M=128 small shapes
  K=256..2304,N≤512 are CPU-preferred; K=2304,N=1024 is ANE-preferred. Core ML's cost model, not a fixed
  M threshold, decides. For M=2304,N=128 the ANE-preferred path (996 µs) is slower than CPU_ONLY (555 µs).
- **int8 matmul: not available through public Core ML.** MIL `mb.matmul` rejects int8/uint8 inputs
  (accepts fp16, fp32, int32 only); no int8×int8 ANE TOPS measurement was possible with public APIs. The
  Apple ~38 TOPS int8 figure remains [unverified] for M4 Max; private `_ANECCompile` path untested.

## Dispatch latency (GAP-ANE-02) [M]

Probe: `probes/npu/ane_dispatch.py` + `ane_run.swift`, 2000 runs each after 50 warmups.
Raw: `probes/results/ANE-dispatch.txt`.

| Graph | Preferred | p50 | p90 | p99 |
|---|---|---:|---:|---:|
| tiny conv (1×1×16×16) CPU-routed | CPU | 30.0 µs | 33.0 µs | 41.0 µs |
| transpose (1,128,2304) | ANE | **119.9 µs** | 132.9 µs | 141.0 µs |
| identity (1,128,2304) | ANE | 201.0 µs | 205.0 µs | 218.0 µs |
| conv (1×1×128×2304) | ANE | 282.9 µs | 289.0 µs | 293.0 µs |
| matmul 128×2304→1152 | ANE | 194 µs | — | 253 µs |

- The smallest ANE-preferred graph tested (transpose of 0.59 MB) takes **~120 µs p50** per Core ML
  `prediction`; the CPU-routed tiny conv takes ~30 µs (host/Core ML overhead floor). This includes host
  marshalling and I/O transfer, not pure hardware submit→complete; the private `_ANEClient` path is needed
  for an isolated hardware dispatch number. At ~100+ µs per Core ML call, 48 visits × several ops per token
  would cost many milliseconds if each were a separate ANE round trip → chain/fuse graphs or use private path.

## Op × dtype support matrix (GAP-ANE-03) [M+S]

Probe: `probes/npu/ane_ops.py` (input shape (1,128,2304) fp16 unless noted; raw
`probes/results/ANE-ops.txt`). `preferred` is Core ML's cost-model choice for a standalone op at this shape;
`supported` is the set of compute devices that can run the op. ANECompiler symbol hints in `PRV-01.md` [S].

| Op | supported | preferred (standalone) | Note |
|---|---|---|---|
| matmul / linear | CPU,GPU,ANE | ANE | preferred CPU for small shapes |
| conv | CPU,GPU,ANE | ANE | 2D conv tested; 1D needs reshape |
| transpose | CPU,GPU,ANE | ANE | |
| softmax | CPU,GPU,ANE | CPU | ANE-supported, cost prefers CPU standalone |
| layer_norm | CPU,GPU,ANE | CPU | |
| rms norm pieces (square, reduce_mean, add, rsqrt, mul) | CPU,GPU,ANE | CPU | no single RMSNorm MIL op |
| tanh, sigmoid, silu, gelu, exp, log, sqrt, rsqrt, pow, relu | CPU,GPU,ANE | CPU | |
| add, mul, div, maximum, select | CPU,GPU,ANE | CPU | |
| reduce_sum, reduce_max, reduce_mean, reduce_l2_norm | CPU,GPU,ANE | CPU | |
| concat, reshape, slice_by_index, tile, cast | CPU,GPU,ANE | CPU | |
| avg_pool, instance_norm, l2_norm | CPU,GPU,ANE | CPU | |
| **topk** | **CPU,GPU only** | CPU | not ANE-supported |
| **reduce_argmax** | **CPU,GPU only** | CPU | not ANE-supported |
| **cumsum** | **CPU,GPU only** | CPU | not ANE-supported |
| gather / pad / clip / scaled_dot_product_attention | not measured | — | converter signature errors; ANECompiler exports Gather/SDPA descs [S] |

- All tested fp16 arithmetic/reduction ops except topk/argmax/cumsum are ANE-supported; standalone
  pointwise ops are cost-routed to CPU at these sizes, so a graph made only of elementwise ops will not use
  the ANE. Matmul/linear/conv/transpose are preferred ANE at large shapes. Router top-k and argmax are
  CPU/GPU-only in Core ML.
- Only fp16 was swept; fp32/int8/bf16 dtype matrix still open (MIL matmul rejects int8; host MTLTensor has
  bf16 but MSL bf16 is unavailable on M4 per GPU probes).

## Limits (GAP-ANE-04) [M/partial]

Probes: `probes/npu/ane_limits.py`, `ane_multi.swift`; raw `probes/results/ANE-limits.txt`,
`ANE-resident.txt`.

| Test | Result |
|---|---|
| M=128,K=2304,N=65536 (weight **302 MB**) | compiled, loaded (8.63 s cold), ran p50 2.66 ms |
| M=128,K=65536,N=64 (weight 8.4 MB) | compiled, loaded, ran p50 1.91 ms |
| M=128,K=32768,N=64 | compiled, loaded, ran p50 1.36 ms |
| N=32768 (151 MB) | p50 4.92 ms (slower than N=65536's 2.66 ms — routing/anomaly not investigated) |
| Resident programs | **32** simultaneous `MLModel` instances of the 5.3 MB matmul loaded in 0.35 s (warm cache); all 32 predicted; process RSS 79.2 MB |

- No compile/load/run failure was hit up to **302 MB weight per program**, N=65536, K=65536, or 32 resident
  programs. Max tensor dims, true on-chip SRAM size, and the exact resident-program limit were not reached
  (limited by test envelope / public API); SRAM cannot be queried via public Core ML.

## Numerics (GAP-ANE-06) [M]

Probes: `probes/npu/ane_numerics.py`, `ane_numerics2.py`; raw `probes/results/ANE-numerics.txt`,
`ANE-numerics2.txt`.

- **Accumulation is fp16, not fp32.** Crafted test x=all-ones, W[:,0] = 2048 at k=0 and 1.0 for k=1..K-1
  (exact fp32 sum = 4351): output = **3200** for K=2304. Sweep of K: 512→2048, 1024→2560, 1152→2624,
  1536→2816, 2048→3072, 2304→3200, 3072→3584, 4608→4096. This is consistent with fp16 accumulation split
  into two K/2 halves (first half 2048, second half K/2), not pure sequential fp16 (2048) and not a
  balanced fp16 tree (4352); exact internal block order still to be pinned down.
- Random 128×2304×128 fp16 matmul: `ALL` and `CPU_ONLY` outputs are **bit-identical** (16384/16384), but
  only **772/16384 (4.7%)** of outputs equal `fp16(fp32 reference)`; max abs error vs fp32 reference 39.8;
  small K=64 max abs err 0.0216, 3366/16384 exact. So Core ML's fp16 matmul (both ANE and CPU paths) is
  low-precision accumulation relative to fp32.
- **Rounding: RNE** on the final fp16 result: crafted exact-halfway product 1.0009765625 × 1.5 =
  1.50146484375 gave 1.501953125 (bits 0x3e02 = round-to-nearest-even), matching both ALL and CPU_ONLY.
- Consequence: ANE fp16 matmul cannot be used for L1 bit-exact mode against the fp32-accumulating cspec;
  it is an L4/measured path (or drafter) unless the rounding model is explicitly calibrated.

## Compile time and cache (GAP-ANE-08) [M]

Probe: `probes/npu/ane_compile.py`; raw `probes/results/ANE-compile.txt`. Chain of L matmuls
(128×2304→1152 then 1152×1152 layers; W2 shared across layers).

| L layers | convert | coremlcompiler | .mlmodelc size | cold load (new process) | warm load (new process) | predict p50 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34 ms | 55 ms | 5.31 MB | 186 ms | 29.9 ms | 204 µs |
| 6 | 84 ms | 55 ms | 7.97 MB | 311 ms | 29.5 ms | 323 µs |
| 24 | 298 ms | 59 ms | 7.98 MB | 574 ms | 31.1 ms | 750 µs |

- `coremlcompiler` only packages the ML Program (~55-59 ms); actual ANE program compilation happens at
  `MLModel` load (cold 186–574 ms, scaling with graph size/weights). **Compiled programs are cached across
  processes**: warm load of the same `.mlmodelc` in a fresh process is ~30 ms (6–19× faster). Cache location
  for our runner is `~/Library/Caches/<executable-name>/com.apple.e5rt.e5bundlecache` (e.g.
  `~/Library/Caches/ane_run/...` grew to 406 MB across the sweep); `~/Library/Caches/com.apple.e5rt.e5bundlecache`
  exists but stayed 0 B. Keep the cache across runs; deleting it restores cold compile cost.
- Cold load time scales with weight size: 5.3 MB 186 ms; 18.9 MB 566 ms; 37.7 MB 1.13 s; 75.5 MB 2.33 s;
  151 MB 4.31 s; 302 MB 8.63 s (~28 ms/MB in this runner).

## Per-gap status
- **GAP-ANE-01 (peak throughput):** **partial** — fp16 shape/batch sweep 32 shapes done [M], peak 9.88 TFLOPS;
  int8 not measurable via public MIL (matmul rejects int8/uint8); private path and full dtype sweep open.
- **GAP-ANE-02 (dispatch latency):** **partial** — smallest ANE-preferred Core ML graph ~120 µs p50 (transpose
  0.59 MB), CPU floor ~30 µs; pure hardware submit→complete still needs private `_ANEClient`.
- **GAP-ANE-03 (ops/dtypes):** **partial** — fp16 op support matrix done [M]: all tested ops ANE-supported
  except topk/argmax/cumsum (CPU/GPU only); matmul/linear/conv/transpose preferred ANE, standalone pointwise
  preferred CPU; fp32/int8/bf16 matrix and gather/pad/SDPA still open.
- **GAP-ANE-04 (limits):** **partial** — no failure up to 302 MB weights, N=65536, K=65536, 32 resident
  programs [M]; max dims/SRAM/resident ceiling not reached.
- **GAP-ANE-05 (IOSurface aliasing):** **open** — not probed.
- **GAP-ANE-06 (numerics):** **closed** — fp16 accumulation confirmed [M] (not fp32), RNE final rounding;
  exact internal block order documented as caveat; consequence: L4-only vs fp32 cspec.
- **GAP-ANE-07 (private path):** **closed** — capability comparison table with sources [S] + device info [M];
  private compile/evaluate/weight-update behaviour not tested (follow-up).
- **GAP-ANE-08 (compile time/cache):** **closed** — compile/load times for 1/6/24 layers [M], cross-process
  cache yes (warm ~30 ms vs cold 186–574 ms); cache path identified.

## Tags
- [M] tooling versions, _ANEDeviceInfo values, compute-plan routing, sweep timings, op support, limits,
  numerics, compile/cache, IOReport ANE energy.
- [S] private framework symbol inventory and SDK headers.
- [E] derived energy per matmul (~5.0 mJ/predict).
