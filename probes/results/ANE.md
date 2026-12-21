# ANE — light Core ML / AppleNeuralEngine exploration (GAP-ANE-01/02/03/04/07/08)

Machine: Mac16,6 Apple M4 Max, macOS 26.5.2 (25F84), Xcode 26.6 [M].
Light exploration only: no 1000-run sweeps, no long CPU stress; one ~1.6 s ANE matmul loop was used to
confirm the ANE energy channel. All temp venvs/models live under
`/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode/`.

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

## Per-gap status
- **GAP-ANE-01 (peak throughput):** partial. Core ML pipeline works; light matmul probe gives ~6.3–6.6 TFLOPS
  fp16 for 2304×3072 on ANE [M]; int8 not measured, batch/shape sweep not done, 1000-run n≥5 not done.
- **GAP-ANE-02 (dispatch latency):** partial. Tiny graph 0.044–0.052 ms and M=128 ANE 0.202 ms measured [M];
  true ANE submit→complete latency distribution (p50/p99, empty/tiny ANE graph) not isolated.
- **GAP-ANE-03 (ops/dtypes):** partial. Native op hints from ANECompiler exports [S]; Core ML routing shows
  matmul→ANE for M≥128 and CPU for M≤64 [M]; full op × dtype matrix and fallback inspection not done.
- **GAP-ANE-04 (limits):** partial/open. 1 ANE, 16 cores, architecture h16g [M]; max tensor dims, SRAM size,
  weight-size per program, resident program count not measured.
- **GAP-ANE-07 (private path):** partial/closed for capability inventory. Symbol-level comparison table above [S];
  no private compile/evaluate/weight-update experiment yet.
- **GAP-ANE-08 (compile time/cache):** partial. Model load/compile times measured [M] (0.05–0.59 s);
  layer-count scaling and cross-run cache reuse not yet measured.

## Tags
- [M] tooling versions, _ANEDeviceInfo values, compute-plan routing, timings, load times, IOReport ANE energy.
- [S] private framework symbol inventory and SDK headers.
- [E] derived energy per matmul (~5.0 mJ/predict).
