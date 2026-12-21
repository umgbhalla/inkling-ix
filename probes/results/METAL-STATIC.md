# Metal features for LLM inference on M4 Max — static + compile-only inventory

Status: **static-only + compile-only** (no Metal device, command queue, command buffer, or GPU
runtime work was performed). Machine: Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84,
Xcode 26.6). Toolchain: `Apple metal version 32023.883 (metalfe-32023.883)`, target
`air64_v28-apple-macosx26.0.0`, SDK 26.5 [M, `xcrun metal --version` and AIR target triple].

Tags: **[S]** header/spec source, **[M]** measured/observed by compile-only probe, **[E]** estimate,
**[unverified]** runtime behavior not executed in this packet.

Artifacts:
- Probes: `probes/metal-undoc/compile/*.metal` (90 source probes)
- Compile logs: `probes/metal-undoc/compile/logs/*.log`
- AIR outputs: `probes/metal-undoc/compile/air/*.air` (produced with
  `xcrun metal -std=metal4.0 -S -c <probe>.metal -o air/<probe>.air`, 10 s timeout via
  `probes/metal-undoc/guard.py`; no GPU work)
- Header roots:
  - SDK: `$(xcrun --show-sdk-path)/System/Library/Frameworks/Metal.framework/Headers/`
  - MSL: `/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/32023/Libraries/lib/clang/32023.884/include/metal/`
  - MPP: `$(xcrun --show-sdk-path)/System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers/`

## 1. Top candidates (ranked by expected inference value / safety)

| Rank | Candidate | Evidence | Inference value | Safety / risk |
|---:|---|---|---|---|
| 1 | **Source-level FP-contract control for exact mode**: `#pragma clang fp contract(off)` or `#pragma STDC FP_CONTRACT OFF` plus `MTLCompileOptions.mathMode = safe` and `mathFloatingPointFunctions = precise` (or `metal::precise::*`) | [M] probes 54, 92, 93, 94; [S] `MTLLibrary.h:255-287,300-320,365-405`, `metal_math:12,22,1547` | Determinism/L1: removes hidden FMA contraction and selects non-fast `air.exp`/`air.rsqrt`/`air.sin`; no GPU runtime needed to prove AIR shape | Compile-only safe. Runtime bit-exactness vs CPU twin still needs paired probe [unverified]. Default toolchain is fast-math (`-ffast-math -ffp-contract=fast`), so this is essential for L1 exact mode. |
| 2 | **Native `bfloat` scalar/vector + bfloat simdgroup_matrix (including f32 accumulator)** | [M] probes 04, 05, 55, 56, 58; [S] `metal_config:1507,1686`, `metal_simdgroup_matrix:103-107`, `metal_extended_vector:120-126`, `metal_tensor:80-90` | Halves weight/activation bytes vs fp32; bf16×bf16→f32 in `simdgroup_matrix` and MPP compile. Note: type is `bfloat`, **not** `bfloat16` (see §4.1). | Compile-only safe; numerics are L4/needs measurement (bf16 is lossy). Runtime performance on M4 unknown [unverified]. |
| 3 | **Int4 weight support in MPP/tensor**: `int4b_format`/`uint4b_format`, `tensor<device int4b_format,...>`, `matmul2d` half×int4b→half/f32, bf16×int4b→f32, int8×int4b→int32, uint8×uint4b→int32 | [M] probes 06, 15, 61, 65, 66; [S] `MPPTensorOpsMatMul2d.h:10-66`, `metal_packed_numeric:15-20,82-111`, `MPPTensorOpsTypes.h:30-56,100-125`, `MTLTensor.h:31-32` | W4A16/W4A8/W4A32 quantized matmul paths compile; host `MTLTensorDataTypeInt4/UInt4` available macOS 26.4+ | Compile-only safe. Runtime hardware/backend behavior and accuracy on M4 unverified [unverified]; MPP is externally lowered (§4.3). |
| 4 | **MPP cooperative_tensor fused epilogue / chaining / reductions**: destination cooperative tensor, load/store, `is_valid_element`, `get_multidimensional_index`, left/right input cooperative tensors, row/column reduction, iterator compatibility | [M] probes 27, 30, 41, 46, 57, 79, 87; [S] `metal_cooperative_tensor:307,413-497`, `MPPTensorOpsMatMul2d.h:434-631`, `MPPTensorOpsConvolution2d.h:110-170` | Fuse bias/activation/normalization into matmul output in registers; chain matmul outputs without device-memory round trip; reduce rows/columns for softmax-like work | Compile-only safe but **narrow constraints**: single SIMD group for cooperative inputs/reductions, both-input cooperative matmul requires m/n/k ∈ {16,32} and at least one = 32 [S `MPPTensorOpsMatMul2dImpl.h:4249-4252,8791-8862`]; cooperative tensor pipelines must set `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup` [S `MTL4ComputePipeline.h:49-52`]. Runtime correctness unverified. |
| 5 | **MPP `matmul2d` compile-time knobs**: transpose_left/right, `mode::multiply_accumulate`, `relaxed_precision` (true/false), static K tile, `execution_simdgroups<N>`/`execution_simdgroup`/`execution_thread` | [M] probes 09, 11, 12, 26, 38, 48, 70, 71, 72, 73; [S] `MPPTensorOpsMatMul2d.h:349-412` | Tiling/transpose/mode flexibility; `relaxed_precision=true` is a named L4 lever for FAST mode | `relaxed_precision=true` is explicitly accuracy-sacrificing; never in exact mode. Compile-only safe; runtime effect/perf unknown [unverified]. |
| 6 | **Tensor API semantics**: `tensor<device T, extents/dextents>`, `slice`, `slice<...>` for static extents, `operator[]`, `get_extent`/`get_stride`, rank ≤ 16, `tensor_inline` with thread pointer; `MTLTensor` host types/usage/strides | [M] probes 25, 37, 47, 60; [S] `metal_tensor:221,1245-1330,1611-1640,1806-1910`, `MTLTensor.h:17-37,98,110-120,156-204` | Zero-copy tensor views over buffers; compile-time shapes; ML usage bit for ML encoder; sub-byte strides 128 B alignment | Compile-only safe; MTL4 needs residency sets (already measured in `GPU.md` GPU-04). `static_slice` does **not** exist in this header (§4.2). |
| 7 | **MTL4 Machine Learning pipeline/encoder** (`MTL4MachineLearningPipelineDescriptor`, `MTL4MachineLearningCommandEncoder`, `dispatchNetworkWithIntermediatesHeap:`) | [S] `MTL4MachineLearningPipeline.h:23-94`, `MTL4MachineLearningCommandEncoder.h:24-49`, `MTL4Compiler.h:85,370-380`, `MTL4CommandBuffer.h:135` | Potentially dispatch a whole ML network graph with intermediate heap sizing; likely higher-level than per-kernel dispatch | **Poorly documented / untested**: no MSL-side function convention found in headers; runtime behavior/availability unverified [unverified]. Treat as research probe only. |
| 8 | **MTL4 offline/pipeline tooling**: `MTL4PipelineDataSetSerializer` (capture descriptors/binaries, `metal-tt` offline binary generator), `MTL4Archive`, binary functions, static/dynamic linking, `MTL4CompilerTaskOptions.lookupArchives` | [S] `MTL4PipelineDataSetSerializer.h:22-83`, `MTL4Archive.h:49-121`, `MTL4Compiler.h:45-75,108-380`, `MTL4BinaryFunctionDescriptor.h:20-42`, `MTL4LinkingDescriptor.h:31-65`, `MTLLibrary.h:335-361`, `MTLDynamicLibrary.h:47-77`, `MTLLinkedFunctions.h:34-54`, `MTLFunctionDescriptor.h:26-46` | Cold-start reduction, shader specializations, pipeline-independent handles, private function linking | Host-side compile/link only; runtime unverified [unverified]. `metal-tt` and `metal-source` exist in the toolchain [M]. |
| 9 | **MTL4 profiling/timing**: `MTL4CounterHeap` timestamp heaps, relaxed vs precise granularity, GPU-side resolve, `MTL4CommitFeedback.GPUStartTime/GPUEndTime` | [S] `MTL4Counters.h:17-102`, `MTL4CommandBuffer.h:172,206`, `MTL4ComputeCommandEncoder.h:743`, `MTL4CommitFeedback.h:37-40` | Per-kernel/per-stage timing without CPU round trips; precise vs relaxed trade | Runtime only [unverified]; precise timestamps may split encoders [S `MTL4Counters.h:49`]. |
| 10 | **Memory/streaming host APIs**: `MTLResidencySet`, `MTLTextureViewPool`/`MTLResourceViewPool`, placement heaps + sparse buffers/textures (`MTL4CommandQueue` mapping ops), `MTLIOCommandQueue` + `MTLIOCompressor` | [S] `MTLResidencySet.h:47-134`, `MTLTextureViewPool.h:21-60`, `MTLResourceViewPool.h:22-56`, `MTLHeap.h:24-112,225-249`, `MTL4CommandQueue.h:126-207,352-430`, `MTLIOCommandQueue.h:24-176`, `MTLIOCommandBuffer.h:56-94`, `MTLDevice.h:1056-1091`, `MTLIOCompressor.h` | KV-cache paging/aliasing, weight streaming from disk, lightweight texture views, residency control | Runtime only [unverified]; sparse mapping requires `MTLStageResourceState` barrier and placement heap page-size compatibility [S `MTL4CommandQueue.h:352-359`]. |
| 11 | **Atomics/fences/coherence**: `atomic<float>` fetch_add, `atomic_thread_fence` seq_cst, barrier scopes, `coherent(device)` tensor/atomic loads | [M] probes 32, 33, 90; [S] `metal_atomic:140-156,176-260,380-450,658-690`, `metal_types:190-210,222-230` | Cross-thread/group reductions, split-K accumulation, producer/consumer sync | Compile-only safe. Only `memory_order_relaxed` and `memory_order_seq_cst` exist in MSL 4.0 (`memory_order_release` does not compile) [M probe 20]. `atomic_ulong` supports only min/max, not load/store/fetch_add [M probes 80,90; S `metal_atomic:210-260,658-690`]. |
| 12 | **Hidden/internal MSL intrinsics**: `#pragma METAL internals : enable`, `__metal_simdgroup_matrix_8x8_*`, `__metal_load_tensor`, `__metal_simd_*` | [M] probes 34, 50; [S] `metal_simdgroup_matrix:136-172`, `metal_tensor:686-1152`, `metal_simdgroup:87-282` | Direct access to lower-level ops if public wrappers are limiting | **Do not use**: hidden bounds-check flag `__METAL_SIMDGROUP_LOAD_STORE_BOUNDS_CHECK_BOTH__` crashed the Metal compiler (`rc=138`) [M probe 50]. Only NONE path compiled [M probe 34]. Keep out of production. |

## 2. Static inventory

### 2.1 MSL / compiler surface (Metal 4.0, MSL version 400)

- `metal_config` enables for `__METAL_VERSION__ == 400` [S `metal_config:1669-1874`]: notable
  `__HAVE_TENSOR__`, `__HAVE_TENSOR_VECTOR_ACCESSOR__`, `__HAVE_BFLOAT__`, `__HAVE_INT4B_FORMAT_TYPE__`,
  `__HAVE_PACKED_NUMERIC__`, `__HAVE_PACKED_NUMERIC_TYPE__`, `__HAVE_COHERENT__`,
  `__HAVE_MEMORY_COHERENCE__`, `__HAVE_ATOMIC_FENCE__`, `__HAVE_BARRIER_MEMORY_SCOPE__`,
  `__HAVE_EXECUTION_UNIT__`, `__HAVE_LOGGING__`, `__HAVE_FUNCTION_POINTERS__`,
  `__HAVE_FUNCTION_HANDLES__`, `__HAVE_SELECT_FAST_PRECISE_FUNCTIONS__`, `__HAVE_THREAD_SCOPE__`,
  `__HAVE_USER_ANNOTATION__`, `__HAVE_DEVICE_COHERENT_READ_WRITE_TEXTURES__`.
  `__HAVE_TENSOR__` is absent for MSL 3.2 (only added in 4.0); `__HAVE_BFLOAT__` is present in
  both 3.1/3.2 and 4.0 [S `metal_config:1337,1507,1686`; M preprocessor dump shows 208 `__HAVE_*`
  macros under metal4.0].
- `metal_stdlib` includes `metal_cooperative_tensor`, `metal_packed_numeric`, `metal_simdgroup_matrix`,
  `metal_tensor`, `metal_logging`, etc. only under `__METAL__` [S `metal_stdlib:122-149`].
  MetalPerformancePrimitives is **not** in the default header; missing
  `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>` fails with undeclared `mpp`
  [M probe 42].
- `simdgroup_matrix`: only `8×8` is valid (`_valid_simdgroup_matrix_size` returns true only for
  `cols==8 && rows==8`) [S `metal_simdgroup_matrix:24-28`]; element types are gated by
  `is_metal_simdgroup_matrix_element` [S `metal_simdgroup_matrix:83-96`]; typedefs
  `simdgroup_bfloat8x8` (if `__HAVE_BFLOAT__`), `simdgroup_half8x8`, `simdgroup_float8x8`
  [S `metal_simdgroup_matrix:103-107`]. `simdgroup_load/store` accept only `threadgroup`/`device`
  pointers (not `constant`) [S `metal_simdgroup_matrix:147-181`; M probe 23]. `simdgroup_multiply_accumulate`
  accepts mixed floating element types through template `R,T,U,V` [S `metal_simdgroup_matrix:184-223`].
- `bfloat`: scalar `bfloat` is a compiler builtin available under `__HAVE_BFLOAT__`; `bfloat2/3/4`
  are defined [S `metal_extended_vector:120-123`], while `bfloat8/bfloat16` are vector-of-8/16
  typedefs only under `__HAVE_NATIVE_WIDE_VECTORS__`; otherwise they are reserved incomplete
  `__Reserved_Name__Do_not_use_bfloat8/16` [S `metal_extended_vector:124-129`]. `float8` is likewise
  reserved/incomplete on this target [S `metal_extended_vector:151`; M probe 07 fails].
- `metal_packed_numeric`: `int4b_format`/`uint4b_format` tags, `packed_numeric_type<Format,N>`,
  `packed_int4b<N>`/`packed_uint4b<N>` [S `metal_packed_numeric:15-20,82-111`].
- `metal_tensor`: rank ≤ 16 [S `metal_tensor:221`]; element types include half/bfloat/float/int/uint/char/
  short/ushort and numeric formats [S `metal_tensor:80-90`]; `operator[]` returns reference
  [S `metal_tensor:1245-1330`]; `slice` has a template `<size_t... OtherExtents>` form and a dynamic
  form [S `metal_tensor:1611-1640`]; `tensor_inline` constructors take a thread pointer + extents
  [S `metal_tensor:1806-1910`]; no `static_slice` method exists anywhere in this header (only stale
  doc comments in MPP) [S `MPPTensorOpsMatMul2d.h:143-194`].
- `metal_cooperative_tensor`: `get_capacity`, `is_valid_element`, `get_multidimensional_index`,
  `operator[]`, `load`/`store` with tensor handles/inline [S `metal_cooperative_tensor:413-497`];
  the class carries `[[sizeas(Layout::thread_storage_size())]]` [S `metal_cooperative_tensor:307`].
  There is no `get_mask` method; MPP docs use `get_mask` but the actual API is `is_valid_element`
  [S `MPPTensorOpsMatMul2d.h:259-280` vs `metal_cooperative_tensor:418-430`].
- `metal_atomic`: `memory_order` has only `relaxed` and (with `__HAVE_ATOMIC_FENCE__`) `seq_cst`
  [S `metal_types:190-197`]; `thread_scope` thread/simdgroup/threadgroup/device [S `metal_types:200-210`];
  `atomic_thread_fence(flags, order, scope)` [S `metal_atomic:152-156`]; valid load/store/exchange/fetch
  types include int/uint/float/bool, **not ulong** [S `metal_atomic:210-260,380-450`];
  `atomic_max_explicit`/`atomic_min_explicit` additionally support `ulong` under
  `__HAVE_ATOMIC_ULONG_MIN_MAX__` [S `metal_atomic:658-690`].
- `memory_coherence` / `coherent(device)` types [S `metal_types:222-230`], tensor overloads
  [S `metal_tensor:1290-1330,1360-1380`], atomic overloads [S `metal_atomic:199-204,249-253`].
- `metal_math`: `namespace fast` [S `metal_math:22`] and `namespace precise` [S `metal_math:1547`];
  top-level functions select fast vs precise via `__METAL_MATH_FP32_FUNCTIONS_FAST__`
  [S `metal_math:12-18`]; `metal::precise::exp` emits `air.exp` vs `air.fast_exp` [M probe 86].
- `metal_simdgroup`: `simd_vote` (`all`/`any`, explicit `vote_t` conversion), `simd_ballot`,
  `simd_active_threads_mask`, `simd_all/any`, reductions, shuffles, prefix ops, `simd_is_first`
  [S `metal_simdgroup:74-282`].
- `metal_logging`: `os_log` constructor is `constant`-qualified; methods `log`, `log_info`,
  `log_debug`, `log_error`, `log_fault`, `log_with_type`; body compiled only under
  `__METAL_ENABLE_LOGGING__` [S `metal_logging:30-112`].
- Compiler flags: default cc1 flags include `-ffast-math -ffinite-math-only -fapprox-func
  -fno-signed-zeros -mreassociate -freciprocal-math -ffp-contract=fast
  -fmetal-math-fp32-functions=fast` [M `xcrun metal -###`]. `-fmetal-math-mode={fast,relaxed,safe}`,
  `-fmetal-math-fp32-functions={fast,precise}`, `-ffp-contract=off`, `-fno-fast-math`,
  `-fmetal-enable-logging`, `-mmacosx-version-min=26.2` are accepted [M]; `-gpu-family apple9`
  cannot be combined with `-S` (triggers multi-arch assembler error; `-###` shows it targets
  `applegpu_g15g`/`applegpu_g15s` via `applegpu-nt`) [M].

### 2.2 MetalPerformancePrimitives surface

- Supported matmul type table in header comments [S `MPPTensorOpsMatMul2d.h:10-66`]:
  half/float/int8/uint8/bfloat combinations and int4b_format/uint4b_format as right operand;
  destinations half/float/int32/bfloat.
- `matmul2d_descriptor` fields `m,n,k,transpose_left,transpose_right,relaxed_precision,matmul_mode`
  [S `MPPTensorOpsMatMul2d.h:349-380`]; `matmul2d<Descriptor,Scope>` with `run`, cooperative
  destination/input getters, row/column reduction getters [S `MPPTensorOpsMatMul2d.h:391-585`];
  `reduce_rows`/`reduce_columns` and `is_iterator_compatible` [S `MPPTensorOpsMatMul2d.h:588-631`].
- Constraints in implementation: m/n multiples of 8/16 with at least one multiple of 16
  [S `MPPTensorOpsMatMul2dImpl.h:4257-4259`]; K dynamic or multiple of 16 (multiple of 32 for
  sub-byte formats) [S `:4261-4272`]; both cooperative inputs require m/n/k ∈ {16,32} and at least
  one = 32, single SIMD group [S `:4249-4252`]; input cooperative tensors require
  `execution_simdgroup` [S `:3295,3395`]; reduce_rows/columns require single SIMD group
  [S `:8791-8798,8855-8862`]; source cooperative tensor element type must match left input
  [S `:3488`]; cooperative input cannot be transposed [S `:3340,3435,3501,3560`].
- `matmul2d` and `convolution2d` bodies emit `extern "C"` calls into section
  `air.externally_defined` (e.g. `__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32`,
  `..._dv_f16_dv_i4_dv_f16`, `..._dv_i8_dv_i4_dv_i32`, `..._convolution2d_op_run_...`) rather than
  inline instructions at `-S` [M AIR probes 09, 15, 61-73, 17, 30]. Final lowering happens in the
  backend/`metal-tt`; `-S` AIR only reveals the descriptor and selected symbol.
- Deployment-target switch `__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2` changes cooperative
  tensor symbol names (`..._cooperative_destination_*` vs generic `..._cooperative_tensor_*`)
  [S `MPPTensorOpsAvailability.h:10`, `MPPTensorOpsMatMul2dImpl.h:47-219`; M AIR probe 27 with
  `-mmacosx-version-min=26.2` emits the generic symbols].
- `convolution2d`: only `nhwc` activation, `hwio` weights, `groups == 1` [S
  `MPPTensorOpsConvolution2d.h:48-56,110-124`]; descriptor supports strides/dilations/relaxed
  precision/multiply_accumulate [S `:58-101`]; cooperative destination getter [S `:155-170`].

### 2.3 Metal host API surface (Metal 4 / macOS 26)

- **MTL4 ML pipeline / encoder**: `MTL4MachineLearningPipelineDescriptor` with
  `machineLearningFunctionDescriptor`, `setInputDimensions:atBufferIndex:`, input-dimension arrays
  [S `MTL4MachineLearningPipeline.h:23-58`]; `MTL4MachineLearningPipelineState` exposes
  `reflection` and `intermediatesHeapSize` [S `:76-94`]; encoder sets pipeline state/argument
  table and `dispatchNetworkWithIntermediatesHeap:` [S `MTL4MachineLearningCommandEncoder.h:24-49`];
  `MTL4CommandBuffer.machineLearningCommandEncoder` [S `MTL4CommandBuffer.h:135`];
  `MTL4Compiler.newMachineLearningPipelineStateWithDescriptor:` [S `MTL4Compiler.h:370-380`].
- **Compile options** `MTLCompileOptions`: `preprocessorMacros`, deprecated `fastMathEnabled`,
  `mathMode` (safe/relaxed/fast), `mathFloatingPointFunctions` (fast/precise), `languageVersion`
  (4.0 available macOS 26), `libraryType`/`installName`/`libraries`, `preserveInvariance`,
  `optimizationLevel`, `compileSymbolVisibility`, `allowReferencingUndefinedSymbols`,
  `maxTotalThreadsPerThreadgroup`, `requiredThreadsPerThreadgroup`, `enableLogging`
  [S `MTLLibrary.h:255-287,291-405`]. No explicit FP-contract property exists; use source pragma.
- **MTL4 library/function/compiler/linking**: `MTL4LibraryDescriptor` source/options/name
  [S `MTL4LibraryDescriptor.h:23-32`]; function descriptor subclasses: library function
  [S `MTL4LibraryFunctionDescriptor.h:22-28`], specialized constants
  [S `MTL4SpecializedFunctionDescriptor.h:24-33`], stitched graph
  [S `MTL4StitchedFunctionDescriptor.h:22-28`], binary function
  [S `MTL4BinaryFunctionDescriptor.h:20-42`, `MTL4BinaryFunction.h:24-31`]; static linking with
  private functions/groups and dynamic linking with binary functions/preloaded libraries/max call
  stack depth [S `MTL4LinkingDescriptor.h:31-65`]; `MTL4CompilerDescriptor.pipelineDataSetSerializer`,
  `MTL4CompilerTaskOptions.lookupArchives`, sync/async library/pipeline/binary/ML pipeline creation
  [S `MTL4Compiler.h:45-75,90-380`].
- **Offline pipeline serialization/archive**: `MTL4PipelineDataSetSerializerConfiguration`
  CaptureDescriptors/CaptureBinaries [S `MTL4PipelineDataSetSerializer.h:22-34`], descriptor and
  serializer methods `serializeAsArchiveAndFlushToURL:` / `serializeAsPipelinesScriptWithError:`
  for `metal-tt` [S `:39-83`]; `MTL4Archive` pipeline/binary function creation
  [S `MTL4Archive.h:49-121`]; device factories `newCompilerWithDescriptor:`,
  `newArchiveWithURL:`, `newPipelineDataSetSerializerWithDescriptor:` [S `MTLDevice.h:1439-1463`].
  Legacy path: `MTLFunctionOptions` (`CompileToBinary`, `StoreFunctionInMetalPipelinesScript`,
  `FailOnBinaryArchiveMiss`, `PipelineIndependent`) [S `MTLFunctionDescriptor.h:26-46`];
  `MTLLinkedFunctions` functions/binaryFunctions/groups/privateFunctions
  [S `MTLLinkedFunctions.h:34-54`]; `MTLDynamicLibrary` + `serializeToURL:`
  [S `MTLDynamicLibrary.h:47-77`]; `MTLLibrary` dynamic library options [S `MTLLibrary.h:335-361`].
- **MTL4 command encoding**: `MTL4CommandBuffer` begin/end with allocator, options/logState,
  `machineLearningCommandEncoder`, `useResidencySet`, `writeTimestampIntoHeap:`,
  `resolveCounterHeap:...` [S `MTL4CommandBuffer.h:32-40,71-103,135-210`];
  `MTL4CommandQueue` commits arrays of command buffers (with optional `MTL4CommitOptions`),
  `signalEvent`/`waitForEvent`, residency set add/remove, sparse texture/buffer mapping update/copy
  [S `MTL4CommandQueue.h:63-68,234-274,318-430`]; error codes include `Timeout`, `OutOfMemory`,
  `DeviceRemoved`, `AccessRevoked` [S `:27-48`]; encoder barriers
  `barrierAfterQueueStages`/`barrierAfterStages`/`barrierAfterEncoderStages` and fences with
  `MTL4VisibilityOptions` [S `MTL4CommandEncoder.h:19-148`].
- **MTL4 compute encoder / pipeline / argument table**: `setThreadgroupMemoryLength:` (multiple of
  16 B), dispatchThreads/Threadgroups, indirect dispatch, executeCommandsInBuffer, copyFromTensor,
  writeTimestampWithGranularity [S `MTL4ComputeCommandEncoder.h:59-139,439-444,743-744`];
  `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup` required for CooperativeTensors
  [S `MTL4ComputePipeline.h:49-52`]; `MTL4ArgumentTableDescriptor` max buffer 31 / texture 128 /
  sampler 16 and setAddress/setResource/setTexture/setSamplerState
  [S `MTL4ArgumentTable.h:27-118`]; `MTL4ShaderReflection` binding/buffer-type info
  [S `MTL4PipelineState.h:21-30,84-104`].
- **Counters / timing**: `MTL4TimestampHeapEntry`, counter heap type timestamp, timestamp granularity
  relaxed/precise, `resolveCounterRange:`/`invalidateCounterRange:`
  [S `MTL4Counters.h:17-102`]; device `newCounterHeapWithDescriptor:`,
  `sizeOfCounterHeapEntry:` [S `MTLDevice.h:1492-1510`]; commit feedback `GPUStartTime`/`GPUEndTime`
  [S `MTL4CommitFeedback.h:31-40`].
- **Tensors**: `MTLTensorDataType` includes float32/float16/bfloat16/int8/uint8/int16/uint16/int32/
  uint32 and Int4/UInt4 (macOS 26.4+) [S `MTLTensor.h:17-37`]; max rank 16 [S `:36`];
  `MTLTensorUsageMachineLearning` [S `:95-98`]; ML strides 64 B aligned, sub-byte strides 128 B
  aligned [S `:110-120`]; `MTLTensorDescriptor` properties [S `:130-143`]; `MTLTensor` protocol
  with `gpuResourceID`, `buffer`, `bufferOffset`, `strides`, `dimensions`, `dataType`, `usage`,
  `replaceSliceOrigin:...`, `getBytes:...` [S `:156-204`]; buffer-backed tensor requires offset 0
  for ML usage and 128 B alignment for sub-byte [S `MTLBuffer.h:70-83`]; device
  `tensorSizeAndAlignWithDescriptor:` and `newTensorWithDescriptor:` [S `MTLDevice.h:1336-1344`].
- **Residency / view pools / sparse / IO**: `MTLResidencySet` request/end/add/remove/commit,
  `allocatedSize` [S `MTLResidencySet.h:47-134`]; `MTLTextureViewPool` lightweight texture/buffer
  views [S `MTLTextureViewPool.h:21-60`] and `MTLResourceViewPool` base ID/copy
  [S `MTLResourceViewPool.h:22-56`], device factory [S `MTLDevice.h:1423`]; placement heaps and
  `maxCompatiblePlacementSparsePageSize` [S `MTLHeap.h:24-112`], placement buffer/texture creation
  [S `MTLHeap.h:225-249`]; placement sparse buffer creation
  `newBufferWithLength:options:placementSparsePageSize:` [S `MTLDevice.h:1478-1480`]; sparse mapping
  structs/methods [S `MTL4CommandQueue.h:126-207,352-430`]; `MTLIOCommandQueue` concurrent/serial,
  priority, max commands in flight, scratch allocator, file handle
  [S `MTLIOCommandQueue.h:24-176`], IO command buffer loadBuffer/loadTexture/copyStatus/commit/wait
  [S `MTLIOCommandBuffer.h:39-94`], compression methods zlib/LZFSE/LZ4/LZMA/LZBitmap
  [S `MTLDevice.h:114-119`] and `newIOFileHandleWithURL:compressionMethod:error:`
  [S `MTLDevice.h:1079-1091`]; `MTLIOCompressor.h` offline compression context API.

## 3. Compile-only feature matrix (all probes under `probes/metal-undoc/compile/`)

Command for each row: `xcrun metal -std=metal4.0 -S -c <id>_*.metal -o air/<id>_*.air`
(default target `air64_v28-apple-macosx26.0.0`), unless noted. `PASS` = exit 0 [M]; `FAIL` = compiler
diagnostic [M]; `CRASH` = compiler crash (exit 138) [M].

### 3.1 Types, matrices, tensors

| Probe | Feature | Result | AIR / note |
|---|---|---|---|
| 01 | `simdgroup_matrix<half,8,8>` multiply/store | PASS | `air.simdgroup_matrix_8x8_multiply_accumulate.v64f16...` |
| 02 | `simdgroup_matrix<half,16,16>` | FAIL | static_assert "invalid size for 'simdgroup_matrix'" (`metal_simdgroup_matrix:24-28,86-94`) |
| 03 | `simdgroup_matrix<float,8,8>` = half×half + half c | PASS | mixed f32 acc: `...multiply_accumulate.v64f32.v64f16.v64f16.v64f16` |
| 04 | scalar `bfloat` arithmetic | PASS | `fadd fast bfloat`; argument type `"bfloat"` |
| 05 | `simdgroup_bfloat8x8` | PASS | `...multiply_accumulate.v64bf16.v64bf16.v64bf16.v64bf16`; also PASS `-std=metal3.2` and `-mmacosx-version-min=26.2` |
| 06 | `packed_int4b<8>` / `packed_uint4b<8>` | PASS | storage-only type (`metal_packed_numeric:82-111`) |
| 07 | `float8` | FAIL | reserved incomplete `__Reserved_Name__Do_not_use_float8` (`metal_extended_vector:151`) |
| 43 | scalar `bfloat16` | FAIL | incomplete reserved vector typedef; use `bfloat` (`metal_extended_vector:124-129`) |
| 49 | `bfloat2(1.0f)` functional cast | FAIL | vector construction from float not allowed; use `bfloat2(bfloat(...),...)` |
| 55 | `bfloat2` element-wise add | PASS | `<2 x bfloat>` fadd |
| 51 | `as_type<bfloat>(ushort & mask)` | FAIL | `&` promoted to int; as_type from int not allowed |
| 56 | `as_type<bfloat>(ushort(0x3F80))`, `bfloat(as_type<ushort>(x))`, bfloat↔float | PASS | bitcast/convert; `air.convert.f.bf16.u.i16` for ushort→bfloat |
| 58 | `simdgroup_matrix<float,8,8>` = bfloat×bfloat + bfloat c | PASS | `...multiply_accumulate.v64f32.v64bf16.v64bf16.v64bf16` |
| 59 | `simdgroup_matrix<int,8,8>` | FAIL | element type static_assert (`metal_simdgroup_matrix:91-94`) |
| 39 | legacy `float4x4` matrix multiply | PASS | legacy `metal_matrix` path (not simdgroup_matrix) |

### 3.2 Tensor / cooperative tensor / MPP

| Probe | Feature | Result | AIR / note |
|---|---|---|---|
| 08 | tensor `static_slice<...>` | FAIL | no member `static_slice`; stale MPP doc `MPPTensorOpsMatMul2d.h:143-194` |
| 10 | MPP matmul with `static_slice` | FAIL | same; `relaxed_precision` tested separately in 26 |
| 25 | `tensor` `slice(...)`, `operator[]`, `get_extent`, `get_stride` | PASS | `air.get_data_pointer_typed_global_tensor`, `air.get_extent_global_tensor`, `air.get_stride_global_tensor` |
| 37 | rank-3 tensor slicing/indexing | PASS | rank 3 tensor ops |
| 60 | static-extent tensor `tensor<..., extents<int,64,32>>` + `slice<64,32>` | PASS | explicit `slice<64,32>` required; default `slice(0,0)` rejected |
| 36 | `tensor_inline` constructed from `device` pointer | FAIL | ctor expects thread-address-space pointer |
| 47 | `tensor_inline` constructed from thread buffer | PASS | `air.init_strided_private_tensor`, `air.get_data_pointer_typed_private_tensor` |
| 09 | MPP `matmul2d` half×half→f32, 64×32, dynamic K, `execution_simdgroups<4>` | PASS | calls `__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32` in `air.externally_defined` |
| 12 | MPP `execution_simdgroup` scope | PASS | same external run symbol |
| 48 | MPP `execution_thread` scope | PASS | `..._run_single_thread_dv_f16_dv_f16_dv_f32` |
| 71 | `execution_simdgroups<1>` | PASS | external run |
| 72 | `execution_simdgroups<8>` | PASS | external run |
| 11 | transpose_left=true + `mode::multiply_accumulate` | PASS | descriptor `{64,32,-1,1,0,0,1}` |
| 70 | transpose_right=true | PASS | descriptor encoded; external run |
| 26 | `relaxed_precision=true` | PASS | descriptor `{64,32,-1,0,0,1,0}` vs 09 `{...,0,0,0,0}` |
| 38 | static K=16 loop | PASS | external run |
| 73 | 64×64×16 | PASS | meets multiple-of-16 rule |
| 74 | 8×8×8 | FAIL | m/n constraint: at least one of M/N multiple of 16; K multiple of 16 (`MPPTensorOpsMatMul2dImpl.h:4257-4272`) |
| 14 | int8×int8→int32 | PASS | external run `dv_i8_dv_i8_dv_i32` |
| 15 | half×int4b_format→half | PASS | external run `dv_f16_dv_i4_dv_f16` |
| 61 | bfloat×int4b_format→f32 | PASS | external run `dv_b16_dv_i4_dv_f32` |
| 62 | float×float→float | PASS | external run `dv_f32_dv_f32_dv_f32` |
| 63 | half×int8→f32 | PASS | external run `dv_f16_dv_i8_dv_f32` |
| 64 | bfloat×half→f32 | PASS | external run `dv_b16_dv_f16_dv_f32` |
| 65 | int8×int4b_format→int32 | PASS | external run `dv_i8_dv_i4_dv_i32` |
| 66 | uint8×uint4b_format→int32 | PASS | external run `dv_ui8_dv_ui4_dv_i32` |
| 67 | uint8×half→half | PASS | external run `dv_ui8_dv_f16_dv_f16` |
| 68 | half×float→float | PASS | external run `dv_f16_dv_f32_dv_f32` |
| 69 | float×half→float | PASS | external run `dv_f32_dv_f16_dv_f32` |
| 16 | bfloat×bfloat→f32 | PASS | external run `dv_b16_dv_b16_dv_f32` |
| 41 | half×half→half with cooperative dest | PASS | `..._run_cooperative_dv_f16_dv_f16_f16` |
| 13 | cooperative dest with `#pragma unroll full` | FAIL | MSL rejects `full` in pragma (stale doc `MPPTensorOpsMatMul2d.h:259,277`); fixed in 27 |
| 27 | cooperative dest (`get_destination_cooperative_tensor`, `is_valid_element`, `get_multidimensional_index`, `store`) | PASS | init/num_elements/get_element_pointer/run/store external calls; with `-mmacosx-version-min=26.2` emits generic `..._cooperative_tensor_*` symbols |
| 30 | convolution2d cooperative dest | PASS | `..._conv2d_cooperative_destination_*` + run/store |
| 28 | reduce_rows with `execution_simdgroups<4>` and rank-2 store | FAIL | requires single SIMD group (`:8791-8798`); store requires rank-1 (`:3797`) |
| 46 | reduce_rows with `execution_simdgroup`, scalar write of reduction | PASS | `..._reduce_rows_f32` |
| 79 | reduce_columns + `is_iterator_compatible` + max identity | PASS | `..._reduce_columns_f32` |
| 29 | cooperative input tensors with wrong template args | FAIL | template expects element types, not tensor types |
| 45 | cooperative input tensors with `execution_simdgroups<4>` | FAIL | "Input cooperative tensors require a single SIMD group" (`:3295,3395`) |
| 57 | left/right input cooperative tensors with `execution_simdgroup`, 32×32×16 | PASS | load + `..._run_cooperative_f16_f16_f32` |
| 87 | chained matmul: op1 dest coop → op2 left input coop, 32×32×16 then 32×32×32 | PASS | both external run symbols; no device-memory round trip in AIR |
| 17 | convolution2d half×half→f32 | PASS | `..._convolution2d_op_run_dv_f16_dv_f16_dv_f32` |
| 75 | convolution2d float×float→float | PASS | external conv run |
| 76 | convolution2d bfloat×bfloat→f32 | PASS | external conv run |
| 77 | convolution2d int8×int8→int32 | PASS | external conv run |
| 78 | convolution2d groups=2 | FAIL | static_assert "only group size 1 supported currently" (`MPPTensorOpsConvolution2d.h:119`) |
| 42 | MPP used without MPP include | FAIL | `mpp` undeclared; default header does not include MPP |

### 3.3 SIMD, atomics, coherence, logging, hidden internals

| Probe | Feature | Result | AIR / note |
|---|---|---|---|
| 19 | `simd_ballot` assigned to `uint` | FAIL | returns `simd_vote`; convert via `vote_t` |
| 31 | `simd_sum`, `simd_prefix_inclusive_sum`, `simd_shuffle_xor`, `simd_ballot`, `simd_max`, `simd_is_first` | PASS | `air.simd_sum.f32`, `air.simd_ballot.i64`, etc. |
| 91 | `simd_vote::all/any`, `simd_broadcast_first`, `simd_shuffle_down/rotate_up`, `simd_prefix_exclusive_sum` | PASS | `air.simd_vote_all/any.i64`, `air.simd_shuffle_*` |
| 20 | `memory_order_release` fence | FAIL | only `relaxed`/`seq_cst` exist (`metal_types:190-197`) |
| 32 | `atomic<float>` fetch_add + `atomic_thread_fence(seq_cst)` + barriers | PASS | `air.atomic.global.add.f32`, `air.atomic.fence`, `air.wg.barrier`, `air.simdgroup.barrier` |
| 33 | `tensor<device coherent(device) half,...>` + `device coherent(device) atomic<float>*` | PASS | emits `air.load.device_coherent.f16.p1f16` + atomic add |
| 80 | `atomic_ulong` fetch_add/load/store + `atomic_bool` | FAIL | ulong not in valid load/store/fetch_add types (`metal_atomic:210-260,380-450`) |
| 90 | `atomic_max_explicit`/`atomic_min_explicit` on `atomic_ulong` | PASS | `air.atomic.global.max.u.i64`, `...min.u.i64` |
| 24 | threadgroup memory + `threadgroup_barrier` | PASS | barrier lowered |
| 82 | `simdgroup_load/store` from threadgroup memory | PASS | simdgroup matrix load/store |
| 83, 89 | `simdgroup_matrix` `operator*`, `operator*=`, `simdgroup_multiply` | PASS | lowers to `air.simdgroup_matrix_8x8_multiply_accumulate` |
| 34 | hidden `__metal_simdgroup_matrix_8x8_*` with `BOUNDS_CHECK_NONE` | PASS | direct `air.simdgroup_matrix_8x8_*` calls |
| 50 | hidden intrinsic with `BOUNDS_CHECK_BOTH` | **CRASH** | compiler crash exit 138; do not use |
| 23 | `simdgroup_load` from `constant` pointer | FAIL | only threadgroup/device pointers accepted |
| 81 | `metal::os_log_default.log(...)` | PASS | without logging: log elided to no-op; with `-fmetal-enable-logging`: emits `air.os_log` |
| 81-local (initial) | local `metal::os_log log(...)` | FAIL | constructor is `constant`-address-space only; `log_default` does not exist (method is `log`) |
| 84 | `-DPROBE_MACRO=1.0f` | PASS | macro visible; corresponds to `MTLCompileOptions.preprocessorMacros` |
| 25-forced | force `-D__HAVE_TENSOR__=1` under `-std=metal3.2` | FAIL | `index_sequence` missing in 3.2 headers; tensor requires metal4.0 |

### 3.4 Math/determinism flags (AIR comparison)

| Case | Command / probe | AIR result |
|---|---|---|
| default | 22/54 `-std=metal4.0 -O2` | `fmul fast` + `fadd fast`; `air.fast_exp/rsqrt/sin` |
| contract off | 54 `-ffp-contract=off` | separate `fmul reassoc nnan ninf nsz arcp afn` + `fadd ...` (still fast flags) |
| no fast math | 54 `-fno-fast-math` | `llvm.fmuladd.f32` (FMA **still contracted**) |
| no fast + contract off | 54 `-fno-fast-math -ffp-contract=off` | pure `fmul float` + `fadd float`, no fast flags |
| math mode safe | 54 `-fmetal-math-mode=safe` | `llvm.fmuladd.f32` (still contracted); no fast flags |
| safe + contract off | 54 `-fmetal-math-mode=safe -ffp-contract=off` | pure `fmul float` + `fadd float` |
| source pragma | 92 `#pragma clang fp contract(off)` / 93 `#pragma STDC FP_CONTRACT OFF` (default flags) | separate `fmul` + `fadd`; still fast-math flags |
| source pragma + safe + precise functions | 94 `-fmetal-math-mode=safe -fmetal-math-fp32-functions=precise` | pure `fmul float` + `fadd float`; `air.exp.f32` (not `fast_exp`) |
| explicit precise namespace | 86 `metal::precise::exp` | `air.exp.f32` vs `metal::fast::exp` → `air.fast_exp.f32` |
| precise fp32 functions | 52 `-fmetal-math-fp32-functions=precise` | `air.exp/rsqrt/sin` instead of `air.fast_*` |

## 4. Detailed findings / poorly documented or untested areas

### 4.1 `bfloat` works; `bfloat16` does not (clarifies `GPU.md` GPU-03)

Earlier `GPU.md` GPU-03 says MSL has no bf16 type and `__HAVE_BFLOAT__` is not defined. Compile-only
evidence here shows the scalar MSL type is **`bfloat`**, and it compiles under both `-std=metal4.0`
and `-std=metal3.2` [M probes 04, 05, 55, 56, 58]. `__HAVE_BFLOAT__` is defined in `metal_config`
for MSL 3.1, 3.2 and 4.0 [S `metal_config:1337,1507,1686`; M preprocessor dump]. The name
`bfloat16` is a **vector-of-16** typedef only when `__HAVE_NATIVE_WIDE_VECTORS__` is defined;
otherwise it is the reserved incomplete type `__Reserved_Name__Do_not_use_bfloat16`
[S `metal_extended_vector:120-129`; M probe 43 fails]. This is a likely source of the earlier
"bf16 absent" conclusion. Runtime bf16 matrix throughput/accuracy on M4 was **not** measured here
[unverified]; only compile-side lowering to `air.simdgroup_matrix_8x8_multiply_accumulate.v64bf16`
is proven [M].

### 4.2 Tensor API doc/implementation mismatches

- `static_slice` is shown repeatedly in MPP comments [S `MPPTensorOpsMatMul2d.h:143-194`] but no
  such member exists in `metal_tensor`; probes 08/10 fail [M]. Use `slice(...)` for dynamic extents
  and `slice<extents...>(...)` for static extents (probe 60) [M].
- MPP cooperative example uses `#pragma unroll full` and `cT.get_mask(i)`
  [S `MPPTensorOpsMatMul2d.h:259-280`]; the compiler rejects `full` in the pragma [M probe 13], and
  the actual API is `is_valid_element(i)` [S `metal_cooperative_tensor:418-430`; M probes 27, 46].
- `tensor` element access is `operator[]` (multi-index variadic), not `operator()`; `slice` returns
  a `tensor_offset` view; static-extent tensors reject unparameterized `slice(0,0)` [M probes 25,
  60]. `tensor_inline` requires a thread-address-space pointer (probe 36 vs 47) [M].
- `cooperative_tensor` `load`/`store` and `is_valid_element` are the usable public methods;
  `get_capacity` returns per-thread capacity; `get_multidimensional_index` returns local coords
  [S `metal_cooperative_tensor:413-497`; M probe 27].

### 4.3 MPP is externally lowered, not visible in `-S` AIR

All MPP `matmul2d`/`convolution2d` probes emit calls to `extern "C"` symbols in
`air.externally_defined` (e.g. `__tensorops_impl_matmul2d_op_run_dv_f16_dv_i4_dv_f16`,
`__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f32`) [M AIR 09, 15, 17, 61-73, 87].
Therefore:
- Compile-only probes can prove API/type/dimension acceptance and descriptor encoding, but **not**
  final machine instructions or hardware throughput.
- `relaxed_precision` is encoded in the 20-byte descriptor passed to the backend (byte differs
  between probe 09 `i8 0, i8 0, i8 0` and probe 26 `i8 0, i8 0, i8 1`) [M AIR 09:16, 26:16]; the
  actual numerical/performance effect must be measured at runtime (L4 only).
- `-mmacosx-version-min=26.2` changes cooperative tensor lowering symbols to generic
  `..._cooperative_tensor_*` [M AIR 27], gated by `__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2`
  [S `MPPTensorOpsAvailability.h:10`]. If deployment target is 26.0 (toolchain default), the older
  destination-specific symbols are emitted.

### 4.4 `simdgroup_matrix` capabilities and hidden intrinsics

- Only 8×8 shapes; 16×16 fails [S `metal_simdgroup_matrix:24-28`; M probe 02].
- Mixed-precision accumulation works in both half and bfloat: `float` accumulator with half or
  bfloat A/B/C compiles and emits `air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16...`
  / `.v64f32.v64bf16...` [M probes 03, 58]. Integer matrix types fail [M probe 59].
- `simdgroup_load/store` only accept `threadgroup`/`device` pointers; `constant` fails
  [S `metal_simdgroup_matrix:147-181`; M probe 23].
- Hidden intrinsics under `#pragma METAL internals : enable` compile with
  `__METAL_SIMDGROUP_LOAD_STORE_BOUNDS_CHECK_NONE__` [M probe 34], but the BOUNDS_CHECK_BOTH
  variant crashes the compiler [M probe 50]. This is a compiler bug / unsupported path; avoid.

### 4.5 Determinism and math flags (most important for exact mode)

Default `xcrun metal -std=metal4.0` invokes cc1 with `-ffast-math -ffinite-math-only -fapprox-func
-fno-signed-zeros -mreassociate -freciprocal-math -ffp-contract=fast
-fmetal-math-fp32-functions=fast` [M `-###`]. Consequences:
- Default `exp/rsqrt/sin/pow` lower to `air.fast_*` intrinsics [M probe 35/52].
- `-fmetal-math-mode=safe` removes fast-math attributes but **still contracts `a*b+c` into
  `llvm.fmuladd`** [M probe 54 safe AIR]. `-fno-fast-math` likewise still contracts [M].
- `-ffp-contract=off` prevents contraction, but by itself leaves `reassoc nnan ninf nsz arcp afn`
  flags on the IR [M probe 54]. Combining `-fmetal-math-mode=safe -ffp-contract=off` produces
  pure `fmul float` + `fadd float` with no fast flags [M probe 54 safe+contract_off].
- Source-level `#pragma clang fp contract(off)` and `#pragma STDC FP_CONTRACT OFF` both compile and
  prevent FMA contraction even with default fast-math flags [M probes 92, 93]. This is the only
  source-level control usable through `MTLCompileOptions` (which has no fp-contract property
  [S `MTLLibrary.h:291-405`]).
- `MTLMathFloatingPointFunctionsPrecise` / `metal::precise::` select `air.exp/rsqrt/sin` rather
  than `air.fast_*` [S `MTLLibrary.h:278-287`; M probes 44, 86, 52]. Combining source pragma +
  safe mode + precise functions yields pure separate mul/add and non-fast math calls [M probe 94].
- Exact-mode recommendation: compile with `MTLMathModeSafe` + precise fp32 functions + per-file
  `#pragma clang fp contract(off)` (or `-ffp-contract=off` offline), then verify bitwise against the
  CPU twin at runtime; no runtime bit-exactness was measured here [unverified].

### 4.6 Atomics, fences, barriers, coherence

- `memory_order` only has `relaxed` and `seq_cst` [S `metal_types:190-197`]; `release`/`acquire`
  orders do not exist [M probe 20]. All explicit atomic ops require `memory_order_relaxed`
  [S `metal_atomic:186,237,286,489`].
- `atomic<float>` fetch_add/load/store/exchange/compare_exchange compile [M probe 32; S
  `metal_atomic:380-450`].
- `atomic_ulong` is a special case: `atomic_max_explicit`/`atomic_min_explicit` compile
  [M probe 90; S `metal_atomic:658-690`], but `atomic_load/store/fetch_add` do not [M probe 80;
  S `metal_atomic:210-260,380-450`].
- `atomic_thread_fence(mem_flags, memory_order_seq_cst, thread_scope_device)` compiles to
  `air.atomic.fence` [M probe 32]. `threadgroup_barrier`/`simdgroup_barrier` accept optional scope
  [S `metal_compute:65-84`; M probe 32].
- `coherent(device)` tensor and atomic parameters compile and emit `air.load.device_coherent...`
  [M probe 33], relevant for CPU/ANE/GPU shared buffers; runtime semantics unverified.

### 4.7 Logging

- Local `metal::os_log log(...)` fails because the constructor is `constant`-address-space only
  [S `metal_logging:30-34`; M initial probe 81]. `metal::os_log_default.log(...)` compiles [M probe
  81]. Without `-fmetal-enable-logging` (or `MTLCompileOptions.enableLogging = YES`
  [S `MTLLibrary.h:402-405`]) the log call is compiled away (AIR has only the store) [M]; with
  `-fmetal-enable-logging` it emits `air.os_log` [M]. `log_default` is not a method; use `log`,
  `log_info`, etc. [S `metal_logging:60-105`].

### 4.8 Host-only Metal 4 features (compile-only inventory; runtime unverified)

These are present in the macOS 26 SDK but not exercised (no device creation allowed in this
packet): `MTL4MachineLearningPipeline*`/`MTL4MachineLearningCommandEncoder`,
`MTL4PipelineDataSetSerializer` + `metal-tt`, `MTL4Archive` + binary functions + static/dynamic
linking, `MTL4CompilerTaskOptions.lookupArchives`, `MTL4CounterHeap` timestamp heaps +
`MTL4TimestampGranularityRelaxed/Precise`, `MTL4CommitFeedback` GPUStart/EndTime,
`MTL4CommandQueue` multi-buffer commit/event/fence/residency/sparse mapping ops,
`MTL4ArgumentTable` direct address/resource binding (31 buffers/128 textures/16 samplers),
`MTL4ComputeCommandEncoder` indirect dispatch/ICB/copyFromTensor/timestamps,
`MTLResidencySet`, `MTLTextureViewPool`/`MTLResourceViewPool`, placement/sparse heaps and buffers,
`MTLIOCommandQueue`/`MTLIOCommandBuffer`/`MTLIOCompressor`, `MTLTensor` Int4/UInt4/BFloat16 and
ML usage, `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup` (required for
CooperativeTensors). Citations are in §2.3. All are [unverified] at runtime; only header presence
and compile-only MSL acceptance are established.

## 5. Risk classification

- **Compile-only safe (can be adopted/validated with offline compilation):** math flags/pragmas,
  bfloat types, int4/packed formats, MPP matmul/convolution API/type matrix, tensor/cooperative
  tensor API, simdgroup_matrix mixed precision, atomics/coherent types, logging, MTLCompileOptions
  flags.
- **Runtime risk, must be probed later (not done here):** every MTL4 ML pipeline/archive/compiler/
  serializer/counter/residency/sparse/IO API; actual hardware behavior/accuracy/performance of
  bfloat, int4 MPP matmul, relaxed_precision, cooperative tensor epilogues, hidden intrinsics.
- **Do not use:** hidden bounds-check simdgroup matrix intrinsics (compiler crash [M probe 50]);
  `static_slice`/`get_mask`/`#pragma unroll full` doc examples (do not compile [M]); `memory_order_release`
  (does not exist [M]); `atomic_ulong` load/store/fetch_add [M]; local `os_log` object [M];
  forcing `__HAVE_TENSOR__` in MSL 3.2 [M].
- **Exactness ladder:** bfloat/int4/relaxed_precision/MPP cooperative lowering are L4 candidates
  unless proven bit-exact; source FP-contract pragma + safe mode + precise functions are the
  candidates for L1 exact-mode compilation, pending runtime bitwise comparison [unverified].
