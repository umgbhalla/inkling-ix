# PRV-01 — Private framework class/symbol inventory

Machine: Mac16,6 Apple M4 Max, macOS 26.5.2 (25F84), arm64e, Xcode 26.6 [M].
Method: read-only `dyld_info -exports` / `-section` against binaries resolved from the dyld shared cache,
plus a small `dlopen` + `objc_copyClassNamesForImage` / `class_copyMethodList` metadata dumper
(`probes/prv/objcinventory.m`). No private API was called to change state.
Note: private framework binaries are not on disk; `/System/Library/PrivateFrameworks/<name>.framework/Versions/Current`
contains only `_CodeSignature` and `Resources`. `dyld_info` and `dlopen` resolve them through the shared cache [M].

## Inventory files written (all under `probes/results/private/`)

The raw dumps are no longer in the repository: nothing in the engine used them. The programs in `probes/prv` write them again.

| File | ObjC classes | Exported symbols | Notes |
|---|---:|---:|---|
| `AppleNeuralEngine.txt` | 34 | 133 | ANE runtime client (`_ANEClient`, `_ANEInMemoryModel`, `_ANEModel`, `_ANERequest`, …) |
| `ANECompiler.txt` | 0 | 137 | C compiler API (`_ANECCompile*`, layer desc initializers/validators, mutable weights) |
| `Espresso.txt` | 128 | 6574 | Includes all 292 `e5rt_*` symbols; full export list in `Espresso.exports.txt` |
| `AGXGPURawCounter.txt` | 0 | 5 | C++ `AGXGPURawCounter` backend + Metal counter probe + GPURawCounter probe |
| `GPURawCounter.txt` | 6 | 30 | ObjC source-group/source protocol classes and `GRCCopyAllCounterSourceGroup` |
| `IOGPU.txt` | 47 | 375 | IOGPU device/queue APIs + `IOGPUMetal*` / `IOGPUMetal4*` classes |
| `IOReport.txt` | 0 | 62 | `libIOReport.dylib` exports + channel/group inventory |
| `GPUInfo.txt` | 0 | 18 | Board/ROM/EFI/GPU statistics helpers only |
| `ANEServices.txt` | 1 | 322 | `ANEServicesDeviceOpen`, `ANEServicesProgram*` C API |
| `ANEClientSignals.txt` | 0 | 4 | Version-only export surface |
| `MilAneflow.txt` | 0 | 32 | Version/support exports only |

Counts are [M] from the generated inventory headers.

## Notable classes and symbols

### AppleNeuralEngine (34 ObjC classes)
- `_ANEClient`: `+sharedConnection`, `+sharedPrivateConnection`; `-compileModel:options:qos:error:`,
  `-loadModel:options:qos:error:`, `-loadModelNewInstance:options:modelInstParams:qos:error:`,
  `-evaluateWithModel:options:request:qos:error:`, `-mapIOSurfacesWithModel:request:cacheInference:error:`,
  `-prepareChainingWithModel:options:chainingReq:qos:error:`, `-sessionHintWithModel:hint:options:report:error:`,
  `-beginRealTimeTask` / `-endRealTimeTask`, `-evaluateRealTimeWithModel:options:request:error:`.
- `_ANEInMemoryModel` / `_ANEInMemoryModelDescriptor`: `-compileWithQoS:options:error:`, `-loadWithQoS:options:error:`,
  `-evaluateWithQoS:options:request:error:`, `-mapIOSurfacesWithRequest:cacheInference:error:`, `-saveModelFiles`,
  `-compiledModelExists`, `-unloadWithQoS:error:`.
- `_ANEModel`: `+modelAtURL:key:modelAttributes:`, input/output symbol index helpers, procedure info, cache URL identifier.
- `_ANERequest`: `+requestWithInputs:inputIndices:outputs:outputIndices:perfStats:procedureIndex:` and variants with
  `weightsBuffer:` and `sharedEvents:`; `_ANEBuffer`, `_ANEWeight`, `_ANEChainingRequest`.
- IOSurface/event objects: `_ANEIOSurfaceObject`, `_ANEIOSurfaceOutputSets`, `_ANESharedEvents`,
  `_ANESharedSignalEvent`, `_ANESharedWaitEvent`, `_ANEProgramIOSurfacesMapper`.
- Introspection/telemetry: `_ANEPerformanceStats`, `_ANEPerformanceStatsIOSurface`, `_ANEDeviceInfo`,
  `_ANEDaemonConnection`, `_ANEVirtualClient`, `_ANEProgramForEvaluation`, `_ANEProcedureData`, `_ANELog`.
- Exports include `_ANEValidateMILNetworkOnHost`, `_ANEValidateMLIRNetworkOnHost`, `_ANEValidateNetworkCreate`,
  `_AppleNeuralEngineVersionNumber/String`, `kANEF*` model/compiler option keys, `__ANEDaemonInterface`.
- There is **no** ObjC class named `_ANECompiler` on this build; the compiler surface is the C API in `ANECompiler.framework` [M].

### ANECompiler (C API, 137 exports)
- Entry points: `_ANECCompile`, `_ANECCompileOnline`, `_ANECCompileOffline`, `_ANECCompileJIT`,
  `_ANECCreateModelDictionary`, `_ANECCreateCompilerInputDictionary`, `_ANECCreateCompilerOptionDictionary`,
  `_ANECCreateCompilerInputsCFString`, `_ANECCreateCompilerOptionsCFString`, `_ANECGetDeviceProperty`.
- Mutable weights/procedures: `_ANECGetMutableWeight`, `_ANECGetMutableWeightInfo`, `_ANECGetMutableOperationInfo`,
  `_ANECGetMutableOperationInfoSize`, `_ANECGetMutableProcedureInfoSize`, `_ANECValidateMutableProcedureInfo`.
- Validation: `_ANECUnitValidatorCreate`, `_ANECValidate`, and per-op validators/descriptors including
  Conv, MatrixMult, Linear, Softmax, LayerNorm, InstanceNorm, L2Norm, LRN, MinMaxNorm, Reduction, Gather,
  TopK, Sort, NMS, SDPA, ElementWise, ScaledElementWise, Neuron, Pool, Pad, Reshape, Transpose, Flatten,
  Tile, Concat, Resize/CropResize, SpaceToBatch/Channel, PixelShuffle/Unshuffle, GOC/DynamicGOC, DynamicSlice,
  RingBufferWriter, Random, Dropout, AffineTransform, ArgMinMax/Broadcast/CrossProduct/GlobalArgMinMax/InputView/Reshape/Shape/ResizeAs.
- `_ANECRegisterTunnelingMILOpsets` indicates MIL op-set registration hook [M symbol].

### Espresso (128 ObjC classes, 6574 exports, 292 e5rt symbols)
- ObjC classes include `EspressoContext`, `EspressoNetwork`, `EspressoANEIOSurface`, `EspressoProfilingNetworkANEInfo`,
  `EspressoProfilingANEcompilerAnalytics`, `EspressoPass_*` (many ANE-related passes such as `EspressoPass_wavernn_ane`,
  `EspressoPass_style_transfer_two_nets_onlyanepart`), `_ANECompilerAnalytics`, `_ANEAnalyticsGroup/Layer/Procedure/Task`,
  plus ET training/data classes.
- e5rt symbol families [M counts]: `e5rt_e5_compiler` 55, `e5rt_execution_stream` 52, `e5rt_tensor_desc` 28,
  `e5rt_program_library` 26, `e5rt_precompiled_compute` 24, `e5rt_program_function` 17, `e5rt_tensor_utils` 15,
  `e5rt_io_port` 14, `e5rt_surface_desc` 12, `e5rt_buffer_object` 11, `e5rt_async_event` 11, `e5rt_memory_object` 7,
  `e5rt_operand_desc` 5, `e5rt_surface_object` 4, `e5rt_compute_gpu_device` 4, `e5rt_ane_memory_provider` 2.
- Notable e5rt calls: `e5rt_e5_compiler_create/compile/compile_from_ir_program`,
  `e5rt_e5_compiler_options_set_custom_ane_compiler_options`, `e5rt_e5_compiler_options_set_compute_device_types_mask`,
  `e5rt_buffer_object_create_from_iosurface`, `e5rt_buffer_object_create_from_mtlbuffer`,
  `e5rt_async_event_create_from_iosurface_shared_event`, `e5rt_compute_gpu_device_retain_from_mtl_device`.

### AGXGPURawCounter / GPURawCounter
- `AGXGPURawCounter`: 5 exported C++ symbols: `AGXGPURawCounter::createInstance(unsigned int)`,
  `destroyInstance()`, `instance()`, `sourceBufferMinSize()`, `sourceBufferSizeAlignment()`.
- Strings show sources `Firmware`, `RDE`, `BMPR_RDE`, `APS_USC`; meta counters (GPU cycles, timestamp, sample type,
  encoder ID, kick trace ID, kick slot index, source/sub-source ID); options such as `Period`, `RingBufferSizeInKB`,
  `SourceBufferSizeInKB`, `BufferSizeInKB`, `ShaderProfiler`, `KickTimestamp`, `SWResetOnRead`, `DisableOverlap`,
  `LockGPUPerfState`, `DisableMCH`, `ReduceCDMCluster`, `SingleVDMChannel`.
- `GPURawCounter`: 6 ObjC classes (`_GPURawCounterSourceGroup`, `_GPURawCounterSource`, `_GPURawCounter`,
  `GPURawCounterSelect`, `GPURawCounterSourceTriggerSelect`, `_GPURawCounterSourceTrigger`), exports
  `GRCCopyAllCounterSourceGroup`, `GRCCopyAllCounterSourceGroupWithError`, `GRCReleaseAllCounterSourceGroup`.

### IOGPU (47 ObjC classes, 375 exports)
- `IOGPUMetalDevice`, `IOGPUMetalCommandQueue/CommandBuffer/CommandEncoder`, `IOGPUMetalBuffer/Resource/Heap/Texture`,
  `IOGPUMetalTensor`, `IOGPUMetalResidencySet`, `IOGPUMetalMemoryInfo`, `IOGPUMetalDeviceShmem/Pool`,
  `IOGPUMetal4CommandQueue/CommandBuffer/ComputeCommandEncoder/RenderCommandEncoder/MachineLearningCommandEncoder`.
- C exports include `IOGPUDeviceCreate`, `IOGPUDeviceGetConfig/GetConfig64/GetMemoryData/GetAllocatedSize/GetMaxResourceSize/GetSharedMemorySize`,
  `IOGPUCommandQueueCreate/SubmitCommandBuffers/SignalSharedEvent/WaitSharedEvent`, `IOGPUDeviceCreateDeviceAssertion/Shmem/VNIODesc`.

### GPUInfo / ANEServices / others
- `GPUInfo`: board ID, ROM/EFI version, static/dynamic GPU statistics helpers; no counter sets.
- `ANEServices`: C device/program services (`ANEServicesDeviceOpen/Close`, `ANEServicesProgramCreate/Destroy/Prepare/
  ProcessRequestDirect/Chaining*`, `ANEServicesSessionHintRequest`) plus `ANEServicesLog` class.
- `MilAneflow` and `ANEClientSignals`: version strings and support exports only.

## Tags
- [M] counts, class names, method names, export names and macOS build from the read-only probes above.
- [S] `spec/08-apple-private.md` context and `dyld_info`/Metal SDK headers.

## Status
GAP-PRV-01 closed for read-only inventory. Full method lists are in the inventory files; no state-changing private calls were made.
