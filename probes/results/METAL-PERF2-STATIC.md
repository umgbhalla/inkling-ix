# Metal PERF2 static + compile-only deep dive (M4 Max)

Date: 2026-12-22. Owner: ix-metal. Scope: **static headers + compile-only MSL**; **no Metal device,
queue, command buffer, or GPU runtime work**. All compile commands were short `xcrun metal
-std=metal4.0 -S -c` runs guarded by `probes/metal-undoc/guard.py` and wrapped in
`taskpolicy -b nice -n 19`. Machine/toolchain as prior campaign: M4 Max, macOS 26.5.2, Xcode 26.6,
`Apple metal version 32023.883 (metalfe-32023.883)` [M].

Tags: **[S]** header/toolchain source, **[M]** measured/observed by compile-only probe, **[E]**
estimate/derived, **[unverified]** runtime not executed.

Artifacts:
- 40 MSL probes: `probes/metal-undoc/compile-perf2/*.metal`; logs
  `compile-perf2/logs/*.log`; AIR `compile-perf2/air/*.air`; runner `compile-perf2/run_compile.sh`.
- Prior probes cited: `probes/metal-undoc/compile/{27,30,41,46,57,79,87}_*.metal` and existing
  runtime host recipe `probes/metal-undoc/mpp_bench_bf16.swift`.

## 1. MPP `cooperative_tensor` epilogue / chaining / reductions

### 1.1 API and constraints from headers [S]
- `mpp::tensor_ops::matmul2d<Descriptor, Scope>`: `run(left,right,dest)` takes **lvalues** (`thread
  T &`) [S `MPPTensorOpsMatMul2d.h:391-415`; M logs 12-15 show non-const-ref error on temporaries].
- Cooperative destination layout is created per op by
  `get_destination_cooperative_tensor<LeftOperand,RightOperand,ElementType>()`; valid element
  methods are `get_capacity`, `is_valid_element`, `get_multidimensional_index`,
  `operator[]`, `load`, `store`; layout capacity is `uint16_t` [S `metal_cooperative_tensor:307,
  413-520`; `MPPTensorOpsMatMul2dImpl.h:2500-3220`]. There is no `get_mask` (stale doc example);
  probes use `is_valid_element` [M 27, 46, 79 and perf2 01/02/03/08/09].
- Supported cooperative destination element types: `float/half/bfloat/int32_t` [S
  `MPPTensorOpsMatMul2dImpl.h:3710-3718` (`__reduction_operand_layout`) and destination constraint
  at `:2528-2532`]. Cooperative inputs require `execution_simdgroup` (exactly one SIMD group),
  rank-2 source, `index_type=int`, `coord_type=int`, non-format element type, and cannot be
  transposed [S `:3295-3340` left, `:3394-3435` right, `:3483-3560` copy]. `int4b_format/uint4b_format`
  cannot be a cooperative input [S `:3298-3305,3398-3402`; M 26 fails with "Input cooperative tensor
  element type cannot be a format type"].
- Shape constraints for general SIMD-group scope [S `:4249-4270`]:
  m/n each multiple of 8 (or 16) and at least one of m/n a multiple of 16; static K multiple of 16;
  with int4b/uint4b in either operand static K must be multiple of 32 ("K must be dynamic or a
  multiple of 32 with sub-byte element types"; M 25 confirms this exact static_assert). When **both**
  inputs are cooperative tensors: m,n,k ∈ {16,32} and at least one of m,n,k must equal 32 (M 06
  fails exactly on that assertion; M 07 fails on "Inner dimension cannot be dynamic with input
  cooperative tensors").
- Duplicate `matmul2d_descriptor` identity is required by reductions (`matmul2d_descriptor_is_equal`)
  [S `:3790-3796,8850-8856`].

### 1.2 Fused epilogue — ready MSL [M 01, 02]
`01_epilogue_fused.metal` (PASS [M], 0.70 s): destination `cT` (64x32xK, 4 SIMD groups), second
cooperative tensor `bT` loaded from rank-2 bias tile, then loop over `get_capacity()` guarded by
`is_valid_element`, use `get_multidimensional_index` and `operator[]` for add/scale/clamp/SiLU-ish:
```metal
auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
auto bT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
for (uint16_t i = 0; i < cT.get_capacity(); ++i)
  if (cT.is_valid_element(i)) cT[i] = 0.0f;
bT.load(mBias);
op.run(mA, mB, cT);
for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
  if (cT.is_valid_element(i)) {
    auto idx = cT.get_multidimensional_index(i);
    float x = cT[i] + bT[i];
    x = clamp(x * scale, -8.0f, 8.0f);
    cT[i] = x / (1.0f + exp(-x)) + 0.0f * float(idx[0] + idx[1]);
  }
}
cT.store(mC);
```
`02_epilogue_coord_bias.metal` (PASS [M]) indexes 1-D `col_scale[idx[0]+tgid.x*32]` and
`row_bias[idx[1]+tgid.y*64]` from rank-1 device tensors, proving `idx[0]` = N/dim-0 and `idx[1]` =
M/dim-1 coordinate. AIR emits external cooperative init/load/run/store + `air.fast_exp` (default
fast math) [M air/01, air/02].

### 1.3 Chained matmul — ready MSL and type/shape rules [M 03, 04, 05]
`03_chain_half_f32.metal` (PASS [M]): op1 `32x32x16` half×half→half dest `cT1`; op2 `32x32x32`
uses `cT1` as left cooperative input, right input cooperative loaded from B2, dest `cT2` float:
```metal
mpp::tensor_ops::matmul2d<desc1, execution_simdgroup> op1;   // 32x32x16
auto cT1 = op1.get_destination_cooperative_tensor<decltype(mA), decltype(mB1), half>();
op1.run(mA, mB1, cT1);
mpp::tensor_ops::matmul2d<desc2, execution_simdgroup> op2;   // 32x32x32
auto lT2 = op2.get_left_input_cooperative_tensor<half, half, float>(cT1);
auto rT2 = op2.get_right_input_cooperative_tensor<half, half, float>();
rT2.load(mB2);
auto cT2 = op2.get_destination_cooperative_tensor<decltype(lT2), decltype(rT2), float>();
op2.run(lT2, rT2, cT2);   // op1 result never round-trips to device memory
```
- Shape compatibility: left input source descriptor's width (`n`) must equal destination op's
  static `k` (non-transposed), and source height `m` equals destination op `m` [S `:3334-3340`].
  Right input similarly `src.n == dst.k`/`src.m == dst.k` [S `:3429-3435`].
- `04_chain_f32_acc.metal` (PASS [M]): half×half→**float** `cT1` then float×half→float op2
  (`run_cooperative_f32_f16_f32`) — fused two-matmul chain with f32 accumulator, both SIMD groups=1.
- `05_chain_bfloat_f32.metal` (PASS [M]): bfloat×bfloat→float then float×bfloat→float
  (`run_cooperative_f32_b16_f32`) also compiles.
- Bad chains confirmed: `06` m/n/k=16/16/16 fails "At least one of M, N, or K must be 32";
  `07` op2 dynamic K fails "Inner dimension cannot be dynamic with input cooperative tensors".
- The AIR `cooperative_tensor_copy` external call copies layout from op1 destination to op2 left
  input (descriptor `{32,32,32}` dst vs `{32,32,16}` src) [M air/03, air/04, air/05, air/87].

### 1.4 Row/column reductions and store [M 08, 09, 10, 11, 16; prior 46, 79]
- `reduce_rows(source,destination,op,identity)` and `reduce_columns(...)` require source layout
  `__operand_index == destination` and **scope `execution_simdgroup`** [S `:8785-8798, 8850-8862`;
  M 10 fails with "reduce_rows requires a single SIMD group" for `execution_simdgroups<4>`].
- Row reduction destination layout has `rank()==1` and `__reduction_dim==0`; column reduction has
  `__reduction_dim==1` [S `:3610-3650,8800-8810`]. Storing to a tensor requires **rank-1** tensor
  [S `:3797`; M 11 fails "Tensor must be rank 1" when storing to rank-2].
- Working MSL `08_reduce_rows_store.metal` (PASS [M]): `execution_simdgroup`, `matmul2d<64,32,16>`,
  `rT = op.get_row_reduction_destination_cooperative_tensor<...float>()`,
  `reduce_rows(cT, rT, reduction_operation::sum, 0.0f)`, then `rT.store(R)` with rank-1 device
  float tensor `R`. AIR calls external `..._cooperative_destination_reduce_rows_f32` (identity
  0.0, op 0) and `..._reduction_destination_tensor_store_dv_f32` [M air/08].
- Working MSL `09_reduce_columns_store.metal` (PASS [M]): `reduce_columns(..., max,
  reduction_operation_identity<float>::max_identity)` then `colT.store(Col)`; AIR embeds
  identity `0xC7EFFFFFE0000000` (float lowest) and reduction_dim 1 [M air/09]. The identity
  constants are defined in `MPPTensorOpsMatMul2d.h` (`sum_identity=0`,
  `max_identity=lowest()`, `min_identity=max()`) [S `MPPTensorOpsMatMul2d.h:383-390`].
- `16_reduce_map_iterator.metal` (PASS [M]): `is_iterator_compatible(cT,rT)` and
  `rT.map_iterator(it)` lower to external calls; note `get_iterator(0)` is ambiguous (0 converts to
  null pointer); use a typed `int16_t` index [M log 16].

### 1.5 `requiredThreadsPerThreadgroup` and `execution_simdgroups<N>` [S/M]
- `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup` is **required when the pipeline
  uses CooperativeTensors**; setting it means every dispatch's `threadsPerThreadgroup` must match
  it exactly [S `MTL4ComputePipeline.h:49-52`]. Legacy `MTLComputePipelineDescriptor` has the same
  property [S `MTLComputePipeline.h:147-151`, readable on `MTLComputePipelineState:299-302`].
- `execution_simdgroups<N>`: static_assert `N != 0`; `execution_threads` conversion computes
  `size = N * __metal_get_simdgroup_size()` [S `__exec/units.h:90-185`]. MPP passes that size as
  `threads` into every external op call [M AIR 01/03/08: `%29 = air.get_simdgroup_size()*4` or `*1`].
- MPP header doc example for `execution_simdgroups<4>` dispatches with
  `MTLSizeMake(simdgroupWidth*4, 1, 1)` [S `MPPTensorOpsMatMul2d.h:68-74`]. Therefore set
  **`MTLSizeMake(threadExecutionWidth * N, 1, 1)`**; on M4 `threadExecutionWidth` is 32 [prior
  runtime campaign/M, and `air-nt -archs` shows applegpu g15/g16]; so N=1→(32,1,1), N=4→(128,1,1),
  N=8→(256,1,1). For any kernel using cooperative tensors/reductions, set N=1 `(32,1,1)` and scope
  `execution_simdgroup`. `N` compile-only acceptance: 1,2,4,8,16,32 all PASS; 0 FAIL [M 12/13/14/
  15 + prior 71/72/48]; runtime legality above 16 unverified, and N*32 must fit maxThreads (e.g.
  N=32 =1024 threads) [E].
- Exact runtime dispatch constraints still need a runtime probe [unverified]: whether 2-D
  threadgroup shapes are accepted (use 1-D per MPP doc), and whether legacy `MTLComputePipelineDescriptor`
  also enforces required threads.

## 2. MPP int4b/uint4b runtime host API

### 2.1 Host descriptor [S]
- `MTLTensorDataTypeInt4 = 143`, `MTLTensorDataTypeUInt4 = 144`, both `API_AVAILABLE(macos(26.4),
  ios(26.4))` [S `MTLTensor.h:31-32`]. Other tensor types are macOS 26.0+.
- `MTLTensorDescriptor.dimensions`: sizes **in elements**, first dimension is innermost/contiguous;
  default rank-1 size 1 [S `MTLTensor.h:39-50,100-108,130-135`]. For an MPP right operand B
  (K×N row-major), host dims must be `[N, K]` in int4 elements (matching prior working bf16 recipe
  `[N,K]` in `mpp_bench_bf16.swift` [S/M prior]).
- `strides`: in elements, `strides[0] == 1`; if `usage` includes `.machineLearning`, `strides[1]`
  aligned to 64 B and `strides[i] == strides[i-1]*dimensions[i-1]` for i>1; **if dataType is
  sub-byte, for any i>=1 `strides[i]` is aligned to 128 bytes** (not required for other types,
  recommended) [S `MTLTensor.h:110-120`]. With int4 (2 elements/byte), a 128 B stride alignment
  means padded row stride must be a multiple of 256 int4 elements [E; verify at runtime]. For K=32
  typical first row is 16 B, so a padded stride (e.g. 256 elements = 128 B) is needed if runtime
  enforces this literally; `tensorSizeAndAlignWithDescriptor:` should be probed to confirm [unverified].
- Buffer-backed tensor: `[MTLBuffer newTensorWithDescriptor:offset:error:]`; `offset` **must be 0**
  when usage contains MachineLearning; for sub-byte dataType offset must be 128 B aligned (apply
  128 B alignment for all types for perf) [S `MTLBuffer.h:68-83`]. Device also has
  `newTensorWithDescriptor:error:` and `tensorSizeAndAlignWithDescriptor:` [S `MTLDevice.h:1331-1344`].
- `MTLTensorDataType` maps MSL format: MSL `int4b_format` -> `__tensor_ops_datatype_int4` (signed
  bit|4), `uint4b_format` -> `uint4`; MSL tensor `value_type` for format types is `uchar` and data
  handle is `uchar*` [S `MPPTensorOpsTypes.h:45,50,112-116`; `metal_packed_numeric:48-56,71-110`;
  `metal_tensor:101-115`]. Probe 22 confirms `tensor<device int4b_format,...>` indexing lowers to
  raw `i8*` `air.get_data_pointer_typed_global_tensor` and `operator[]` returns a byte, while
  `get_extent`/`get_stride` are i32; MPP uses the dtype tag externally to interpret nibbles [M 22].
- **Packing order (low vs high nibble, signed two's complement, padding) is NOT documented in any
  local Metal/MPP header** [S search of Metal + MetalPerformancePrimitives + metal headers]. Only
  `packed_numeric_type<Format,N>` storage type (`packed_vec<uchar, N/2>`) and 4-bit format width
  are defined [S `metal_packed_numeric`]. Treat nibble order as [unverified] and determine by
  runtime probe. Recommended probe: A = identity/one-hot half K=32, B = int4 tensor with row bytes
  `0x21,0x43,...`; run `half×int4b→float` (probe 21/20) and read C; compare against both
  low-nibble-first `[1,2,4,3,...]` and high-nibble-first `[2,1,3,4,...]`; also test signed `0xF`
  (-1 vs 15) and padding bytes beyond K. `replaceSliceOrigin`/`getBytes` can verify host bytes are
  stored verbatim [S `MTLTensor.h:156-204`; unverified].

### 2.2 Compiled MSL probes [M 20-26]
- `20_int4b_half_half_k32.metal` PASS: half×int4b→half, static K=32; AIR
  `__tensorops_impl_matmul2d_op_run_dv_f16_dv_i4_dv_f16`, arg type
  `tensor<metal::int4b_format, dextents<int,2>>` [M air/20].
- `21_int4b_half_float_dynk.metal` PASS: half×int4b→float, dynamic K; AIR runs
  `..._dv_f16_dv_i4_dv_f32` [M air/21].
- `23_int4b_uint4b_bfloat.metal` PASS: bfloat×uint4b→float, K=32, `..._dv_b16_dv_ui4_dv_f32` [M].
- `24_int4b_int8_int32.metal` PASS: int8×int4b→int32, K=32, `..._dv_i8_dv_i4_dv_i32` [M].
- `25_int4b_bad_k16.metal` FAIL: "K must be dynamic or a multiple of 32 with sub-byte element types"
  [M log 25].
- `26_int4b_coop_right_bad.metal` FAIL: "Input cooperative tensor element type cannot be a format
  type" (plus input types mismatch/unsupported) [M log 26].
- Prior type coverage remains: bfloat×int4b→f32 (prior 61), uint8×uint4b→i32 (prior 66),
  half×uint4b→half/f32 in MPP table [S `MPPTensorOpsMatMul2d.h:52-61`].

### 2.3 Swift MTL4 host probe recipe (ready-to-adapt) [S/M]
Based on working `mpp_bench_bf16.swift` (prior runtime campaign) with int4 changes:
1. Create shared `MTLBuffer` aligned/large enough for padded int4 rows (offset 0, 128 B aligned).
2. `let d = MTLTensorDescriptor(); d.dimensions = MTLTensorExtents(rank: 2, values: [N, K]);
   d.strides = MTLTensorExtents(rank: 2, values: [1, paddedStride]); d.dataType = raw 143 (Int4)
   or 144 (UInt4) — use `.uint4` if Swift name resolves; availability macOS 26.4+;
   d.usage = [.compute] or [.machineLearning]; d.storageMode = .shared;`
3. `let t = try buf.makeTensor(descriptor: d, offset: 0)` (objc selector
   `newTensorWithDescriptor:offset:error:`; Swift renamed per `Metal.apinotes:642-643`).
4. Residency set must include buffer + tensor; MTL4 arg table binds
   `at.setResource(t.gpuResourceID, bufferIndex: i)` (as in existing `mpp_bench_bf16.swift`;
   header exposes generic `setResource:atBufferIndex:` [S `MTL4ArgumentTable.h:88-94`]).
5. Compute pipeline desc: `MTL4ComputePipelineDescriptor`;
   `requiredThreadsPerThreadgroup = MTLSize(width: 32*N_simdgroups, height: 1, depth: 1)`.
   For `execution_simdgroups<4>` use 128×1×1 [S `MTL4ComputePipeline.h:49-52`, MPP doc
   `MPPTensorOpsMatMul2d.h:68-74`].
6. Validate `makeTensor` with candidate strides (K vs padded to 256 int4 elements) and use
   `device.tensorSizeAndAlign(descriptor:)` first; run tiny correctness test with known nibble
   patterns.

## 3. Function constants / static extents / specialization [M 30-38]

- **Static extents**: `extents<int, K, M>` compiles for MPP inputs; `slice<K,M>(0,0)` returns a
  static slice (probe 30 PASS [M]). Compared with dynamic `dextents<int,2>` (probe 31 PASS [M]),
  the only difference at `-S` AIR is the argument metadata type name:
  `tensor<half, extents<int,16,32>>` vs `tensor<half, dextents<int,2>>`; both call the same
  external `..._run_dv_f16_dv_f16_dv_f32` with identical runtime extents computation [M air/30 vs
  31]. So static extents are validated at compile time and reflected in AIR metadata, but MPP
  backend lowering still occurs downstream (`externally_defined`); no optimized instruction body
  visible offline. Probe 38 static tensor/static slice non-MPP PASS [M].
- **Function constants**: MSL `constant float SCALE_FC [[function_constant(0)]];` compiles to an
  `air.function_constants` metadata record (`{float* @...MTL_FC_INIT_0_f, "float", "SCALE_FC",
  0}`) and a module ctor copying the initializer into the global constant [M air/34]. A
  `constant bool USE_RELAXED [[function_constant(0)]]` selecting between two MPP descriptors
  compiles (probe 32 PASS [M]); AIR contains both full descriptor branches behind a loaded i8
  global, plus `air.function_constants` metadata [M air/32]. Specialization happens at pipeline
  creation (`MTLFunctionConstantValues` + `MTL4SpecializedFunctionDescriptor` /
  `MTLLibrary newFunctionWithName:constantValues:error:`) [S `MTLFunctionConstantValues.h:16-28`,
  `MTL4SpecializedFunctionDescriptor.h:24-33`, `MTLLibrary.h:463-479`].
- **Compile-time preprocessor macro** (`-DSELECT_RELAXED=0/1`, probe 33) removes the branch
  entirely and emits only one descriptor (`{...,1,0}` relaxed? D1 descriptor check; D0 emits strict
  `{64,32,-1,0,0,0,0}`) [M logs/air 33]. For exact mode/OFFLINE specialization prefer
  `MTLCompileOptions.preprocessorMacros` + separate function names or archived pipelines; for
  runtime-specialized variants use `MTLFunctionConstantValues` on a function constant branch. Note
  AIR still contains both MPP external calls for function-constant specialization; only pipeline
  creation specialization removes the unused branch [unverified at runtime; S/M AIR].
- MPP descriptor itself must be `constexpr` template argument, so a function constant cannot be
  passed into `matmul2d_descriptor` directly; branch around two template instantiations (probe 32)
  works [M].

## 4. bf16 accumulation precision clues [S/M]
- Header type table allows both `bfloat×bfloat→bfloat` and `bfloat×bfloat→float` (and
  bfloat×int4b→bfloat/float) [S `MPPTensorOpsMatMul2d.h:34-61`]. No local header states the
  internal accumulator precision; destination element type is the only contract visible.
- Probes 35/36/37 PASS and lower to distinct external symbols:
  `run_dv_b16_dv_b16_dv_f32`, `run_dv_b16_dv_b16_dv_b16`, `run_dv_b16_dv_i4_dv_b16` [M air/35-37].
  Thus `float` destination gives an f32 output type, but whether accumulation is true f32 or
  bf16-based cannot be proven from AIR/headers [unverified].
- `simdgroup_matrix` mixed-precision template explicitly separates result matrix type R and addend
  matrix type V; bfloat×bfloat with float R and bfloat V lowers to
  `air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64bf16` (result `<64 x
  float>`, C operand `<64 x bfloat>`) [S `metal_simdgroup_matrix:184-223`; M prior probe 58 and its
  AIR]. This confirms result/accumulator type is templated but not the per-MAC precision.
- `relaxed_precision` is a descriptor bool (default false) that explicitly allows accuracy loss
  [S `MPPTensorOpsMatMul2d.h:349-380`]; runtime speed/correctness was measured no-gain on M4 in
  prior campaign (`METAL-UNDOC.md`). Need runtime numeric probe (e.g. long K random bf16 sums vs
  float64 reference, compare bf16 vs f32 destination) to establish accumulation precision [unverified].

## 5. G16 ISA / disassembly tools available [M]
- Toolchain has `metal-objdump`, `metal-readobj`, `metal-nt`/`applegpu-nt` (symlink to `air-nt`),
  `metal-tt` (AIR Translator Tool Driver / `air-tt`), `metal-source`, `metal-validate`, `metallib`,
  `air-as` [M `ls` of Metal toolchain bin; `air-nt --help`, `metal-tt -h`].
- `xcrun metal -std=metal4.0 -c 00_disasm_simple.metal -o lib/00_disasm_simple.metallib` succeeds
  in 0.12 s, output 3504 B **LLVM IR bitcode** (AIR), **not** AGX machine code [M log
  disasm_simple_compile + `file format LLVM IR`].
- `metal-objdump --disassemble lib/00_disasm_simple.metallib`,
  `metal-objdump --metallib --disassemble ...`, and `--triple=agx3-apple-macosx26.0.0` all print
  **LLVM IR** (`define void @k`, AIR metadata), no ISA mnemonics, no register counts [M].
  `metal-objdump --disassemble air/00_disasm_simple.air` -> "not recognized as a valid object
  file" [M]. `metal-readobj` warns "bitcode files are not supported" [M]. `metal-objdump --version`
  reports registered targets `agx1/agx2/agx3` and virtual `air32/air64`, plus build table/arch
  strings [M].
- Native translation attempts fail in this Metal toolchain packaging [M]:
  `xcrun air-nt -arch applegpu_g15g -platform_version macos 26.0 26.5 -o out lib/...metallib` ->
  `applegpu-nt: note: [AGX] Plugin interface not implemented: AIRNTEmitObject` / wrapper plugin
  cannot emit object. `-S` -> same for `AIRNTEmitAssembly`. `xcrun metal-tt -arch applegpu_g15g
  ... -o out` invokes `applegpu-nt` and fails identically. `applegpu-nt -S air/...air` also fails
  with wrapper's `AIRNTEmitAssembly` not implemented. So no offline G16/AGX assembly, instruction
  mnemonics, register counts or spill counts are obtainable from this toolchain on this machine;
  only AIR/LLVM IR and MPP external call names are visible.
- `metal-config --air-arch=macos 26.0` -> `air64_v28`; `--air-archs` covers air32/air64 v16..v28;
  `--gpu-family=apple9 --native-archs` lists applegpu_g15g/g15s/g15d/g16p/g16g/g16s/g17p/g17g/g17s/g18p;
  M4 Max is GPU family apple9 [S/M prior]. For actual ISA/register/spill data, use Xcode Metal
  Debugger/GPU capture at runtime (not compile-only; not done here) [E].

## 6. Safety / scope confirmation
- No GPU device, queue, command buffer, or Metal runtime execution was performed.
- All compile probes returned within 0.2-3.2 s; expected failures are compile diagnostics only;
  no compiler crash/panic [M logs].
- Scratch `.metali` from a `-save-temps` attempt removed; generated files only under
  `probes/metal-undoc/compile-perf2/` plus the two report/card files.
