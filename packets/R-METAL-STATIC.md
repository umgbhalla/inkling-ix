```text
id:         R-METAL-STATIC
level:      L4
module:     ix-hwmodel
status:     partial
owner:      subagent (static header inventory + compile-only feature matrix)
depends:    —
produces:   probes/results/METAL-STATIC.md + probes/metal-undoc/compile/
acceptance: findings recorded with [S]/[M]/[E]/[unverified] tags; no GPU runtime work; no existing files modified
branch:     —
```

# GAP-R-METAL-STATIC — findings

Status: **partial** (static + compile-only only; runtime behavior of all MTL4/MPP/bfloat/int4 paths
remains unverified). Full matrix, AIR evidence and exact header citations: `probes/results/METAL-STATIC.md`.
Probe sources: `probes/metal-undoc/compile/*.metal`; AIR: `.../air/*.air`; logs: `.../logs/*.log`.
Toolchain: `Apple metal version 32023.883`, target `air64_v28-apple-macosx26.0.0`, SDK 26.5 [M].
No Metal device/queue/command buffer/GPU runtime was created or run.

## Top findings

- **Determinism (highest value, compile-only safe):** default `xcrun metal -std=metal4.0` is
  fast-math with `-ffp-contract=fast` [M `-###`]. `-fmetal-math-mode=safe` and `-fno-fast-math`
  still contract `a*b+c` to `llvm.fmuladd` [M probes 54]. Source pragmas `#pragma clang fp
  contract(off)` and `#pragma STDC FP_CONTRACT OFF` disable contraction even with default flags
  [M probes 92/93]. `metal::precise::*` / `MTLMathFloatingPointFunctionsPrecise` select
  `air.exp/rsqrt/sin` instead of `air.fast_*` [S `MTLLibrary.h:278-287`, `metal_math:12,22,1547`;
  M probes 44, 52, 86]. Safe mode + precise functions + pragma gives pure `fmul`/`fadd` and
  `air.exp` [M probe 94]. `MTLCompileOptions` has no fp-contract property; the pragma is the
  source-level lever [S `MTLLibrary.h:291-405`]. Runtime bitwise check still needed [unverified].
- **bf16 clarification:** scalar MSL type `bfloat` compiles in metal4.0 and metal3.2, as do
  `bfloat2/3/4`, `simdgroup_bfloat8x8`, and mixed `simdgroup_matrix<float,8,8>` with bfloat inputs
  [M probes 04, 05, 55, 56, 58]. `__HAVE_BFLOAT__` is defined for 3.1/3.2/4.0
  [S `metal_config:1337,1507,1686`]. `bfloat16` is a vector-of-16 typedef only under
  `__HAVE_NATIVE_WIDE_VECTORS__`, else reserved incomplete [S `metal_extended_vector:120-129`;
  M probe 43 fails]. Earlier `GPU.md` GPU-03 "bf16 absent" likely tested `bfloat16`; scalar
  `bfloat` works [M]. Runtime bf16 accuracy/perf on M4 not measured [unverified].
- **Int4/quantized matmul compiles:** `int4b_format`/`uint4b_format`, `packed_int4b`, and MPP
  `matmul2d` half×int4b→half/f32, bfloat×int4b→f32, int8×int4b→int32, uint8×uint4b→int32 all
  compile [M probes 06, 15, 61, 65, 66; S `MPPTensorOpsMatMul2d.h:10-66`,
  `metal_packed_numeric:15-20,82-111`, `MPPTensorOpsTypes.h:30-56,100-125`]. Host
  `MTLTensorDataTypeInt4/UInt4` available macOS 26.4+ [S `MTLTensor.h:31-32`].
- **MPP matmul/conv is externally lowered:** `-S` AIR emits calls to `air.externally_defined`
  symbols (e.g. `__tensorops_impl_matmul2d_op_run_dv_f16_dv_i4_dv_f16`,
  `__tensorops_impl_convolution2d_op_run_...`) [M probes 09, 15, 17, 61-73, 87]. Descriptor encodes
  `relaxed_precision` bit (probe 26 vs 09) [M]; backend effect/perf unknown [unverified]. Deployment
  target >=26.2 switches cooperative tensor symbols to generic `..._cooperative_tensor_*`
  [S `MPPTensorOpsAvailability.h:10`; M probe 27 with `-mmacosx-version-min=26.2`].
- **MPP constraints:** m/n multiples of 8/16 with at least one multiple of 16; K dynamic or
  multiple of 16 (32 for sub-byte); 8×8×8 fails [S `MPPTensorOpsMatMul2dImpl.h:4257-4272`; M probe
  74]. Cooperative input tensors require single SIMD group and m/n/k ∈ {16,32} with at least one 32
  [S `:3295,3395,4249-4252`; M probes 45, 57, 87]. reduce_rows/columns require single SIMD group
  and rank-1 store for reduction tensor [S `:8791-8862,3797`; M probes 28, 46, 79].
  Cooperative destination/input epilogues and chained matmul compile [M probes 27, 30, 41, 57, 87].
  `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup` is required for CooperativeTensors
  [S `MTL4ComputePipeline.h:49-52`].
- **simdgroup_matrix:** only 8×8 [S `metal_simdgroup_matrix:24-28`; M probe 02 fails 16×16];
  half×half→f32 and bfloat×bfloat→f32 mixed accumulators compile [M probes 03, 58]; integer
  element types fail [M probe 59]; load/store accept only threadgroup/device pointers, not
  `constant` [S `metal_simdgroup_matrix:147-181`; M probe 23]. Hidden bounds-check intrinsic
  `__METAL_SIMDGROUP_LOAD_STORE_BOUNDS_CHECK_BOTH__` **crashes the compiler (exit 138)** [M probe
  50]; do not use. NONE bounds path compiles [M probe 34].
- **Tensor API doc mismatches:** `static_slice` appears in MPP comments [S
  `MPPTensorOpsMatMul2d.h:143-194`] but does not exist [M probes 08, 10 fail]; use `slice(...)` or
  `slice<extents...>(...)` for static extents [M probe 60]. `#pragma unroll full` and
  `cT.get_mask(i)` in MPP comments are stale; compiler rejects `full`, actual method is
  `is_valid_element(i)` [M probes 13, 27; S `MPPTensorOpsMatMul2d.h:259-280`,
  `metal_cooperative_tensor:418-430`]. `operator[]` is multi-index element access; rank ≤ 16
  [S `metal_tensor:221,1245-1330`]. `tensor_inline` needs a thread-address-space pointer
  [M probes 36, 47].
- **Atomics/fences/coherence:** only `memory_order_relaxed` and `memory_order_seq_cst` exist
  [S `metal_types:190-197`; M probe 20 `release` fails]. `atomic<float>` fetch_add and seq_cst
  fence compile [M probe 32; S `metal_atomic:152-156,380-450`]. `atomic_ulong` supports only
  `atomic_max/min_explicit`, not load/store/fetch_add [M probes 80, 90; S
  `metal_atomic:210-260,658-690`]. `coherent(device)` tensor/atomic compile and emit
  `air.load.device_coherent` [M probe 33].
- **Logging:** local `metal::os_log` constructor fails (constant-address-space only) [S
  `metal_logging:30-34`; M initial probe 81]; `os_log_default.log(...)` compiles. Without
  `-fmetal-enable-logging` / `MTLCompileOptions.enableLogging` the call is elided; with it emits
  `air.os_log` [M probe 81; S `MTLLibrary.h:402-405`].
- **Host Metal 4 inventory (all runtime unverified):** `MTL4MachineLearningPipeline*` +
  `MTL4MachineLearningCommandEncoder.dispatchNetworkWithIntermediatesHeap:`
  [S `MTL4MachineLearningPipeline.h:23-94`, `MTL4MachineLearningCommandEncoder.h:24-49`,
  `MTL4Compiler.h:370-380`]; `MTL4PipelineDataSetSerializer` + `metal-tt` + `MTL4Archive` +
  binary/static/dynamic linking [S `MTL4PipelineDataSetSerializer.h:22-83`,
  `MTL4Archive.h:49-121`, `MTL4Compiler.h:45-75,108-380`, `MTL4LinkingDescriptor.h:31-65`,
  `MTL4BinaryFunctionDescriptor.h:20-42`, `MTLLibrary.h:335-361`,
  `MTLDynamicLibrary.h:47-77`, `MTLLinkedFunctions.h:34-54`, `MTLFunctionDescriptor.h:26-46`];
  timestamp counter heaps with relaxed/precise granularity + commit feedback GPUStart/EndTime
  [S `MTL4Counters.h:17-102`, `MTL4CommandBuffer.h:172,206`,
  `MTL4ComputeCommandEncoder.h:743`, `MTL4CommitFeedback.h:37-40`];
  `MTL4ArgumentTable` direct address/resource binding (31 buffers/128 textures/16 samplers)
  [S `MTL4ArgumentTable.h:27-118`]; `MTL4ComputeCommandEncoder` indirect dispatch/ICB/
  copyFromTensor [S `MTL4ComputeCommandEncoder.h:59-139,439-444`]; `MTLResidencySet`
  [S `MTLResidencySet.h:47-134`]; `MTLTextureViewPool`/`MTLResourceViewPool`
  [S `MTLTextureViewPool.h:21-60`, `MTLResourceViewPool.h:22-56`]; placement/sparse heaps and
  `MTL4CommandQueue` sparse mapping ops [S `MTLHeap.h:24-112,225-249`,
  `MTL4CommandQueue.h:126-207,352-430`]; `MTLIOCommandQueue`/`MTLIOCommandBuffer`/`MTLIOCompressor`
  [S `MTLIOCommandQueue.h:24-176`, `MTLIOCommandBuffer.h:56-94`, `MTLDevice.h:1056-1091`].
- **Other compile probes:** MPP conv2d half/float/bfloat/int8 compile [M probes 17, 75-77], groups=2
  fails [S `MPPTensorOpsConvolution2d.h:119`; M probe 78]; `-D` macros work [M probe 84]; forcing
  `__HAVE_TENSOR__` in MSL 3.2 fails due missing `index_sequence` [M]; `-gpu-family apple9` cannot
  combine with `-S` (multi-arch assembler error) [M].

## Open / next runtime probes (not run here)

1. Runtime bitwise check of safe + precise + `#pragma clang fp contract(off)` against CPU twin
   (L1 exact-mode candidate).
2. M4 runtime accuracy/throughput of bfloat simdgroup/MPP, half×int4b/bfloat×int4b/int8×int4b MPP,
   and `relaxed_precision=true` (L4 measurements only).
3. MPP cooperative-tensor epilogue/chaining correctness and `requiredThreadsPerThreadgroup`
   behavior under MTL4.
4. MTL4MachineLearningPipeline function convention / dispatch semantics (no MSL docs found).
5. Timestamp counter heap precision and commit feedback latency; placement sparse buffer paging.
