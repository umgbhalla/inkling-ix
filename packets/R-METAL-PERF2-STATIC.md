# R-METAL-PERF2-STATIC — MPP cooperative epilogue/chain/reduction + int4 host + specialization + G16 tooling (compile-only)

Status: complete (static + compile-only). No GPU runtime; no commits. Deliverables:
`probes/results/METAL-PERF2-STATIC.md`, `probes/metal-undoc/compile-perf2/` (40 MSL probes,
logs, AIR, `run_compile.sh`). Evidence tags: [S] header/toolchain source, [M] compile-only
observed, [E] derived estimate, [unverified] needs runtime.

## What was established
1. **cooperative_tensor epilogue/chaining/reductions compile and lower as expected** [M]:
   - `01_epilogue_fused.metal` (bias cooperative load + add/scale/clamp/SiLU-ish; PASS),
     `02_epilogue_coord_bias.metal` (per-column/per-row via `get_multidimensional_index`; PASS).
   - `03_chain_half_f32.metal` (half→half dest as left input, 32x32x16→32x32x32, no device
     round-trip; PASS), `04_chain_f32_acc.metal` (float accumulator chain; PASS),
     `05_chain_bfloat_f32.metal` (bf16 chain; PASS). Bad shapes/dynamic K fail exactly as
     header static_asserts say (`06`, `07`).
   - `08_reduce_rows_store.metal` / `09_reduce_columns_store.metal` (rank-1 store + sum/max
     identities; PASS), `16_reduce_map_iterator.metal` (compat/map; PASS). Reductions require
     single SIMD group and rank-1 store (`10`, `11` fail).
   - Constraints [S]: m,n multiple of 8/16 with at least one multiple 16; static K multiple 16
     (32 for int4b/uint4b); both-input cooperative m,n,k ∈ {16,32} and at least one 32; single
     SIMD group for cooperative inputs/reductions; cooperative input cannot be format/transposed.
2. **Required threads per threadgroup** [S/M]: set
   `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup = MTLSizeMake(threadExecutionWidth*N, 1, 1)`
   for `execution_simdgroups<N>` (M4: (32N,1,1); N=1/4/8 -> 32/128/256). Required for
   CooperativeTensors [S MTL4ComputePipeline.h:49-52]. N=1,2,4,8,16,32 compile; 0 fails [M].
3. **int4b/uint4b host contract** [S/M]: `MTLTensorDataTypeInt4=143`/`UInt4=144` (macOS 26.4+);
   dimensions in elements, dim0 innermost; strides in elements, stride[0]=1, sub-byte strides
   aligned 128 B (=> 256 int4 elements [E]); buffer tensor offset 0 for ML usage and 128 B aligned
   for sub-byte. MSL int4b tensor indexes raw uchar storage; MPP interprets nibbles externally.
   Nibble order/signedness NOT documented in headers [S] — runtime probe recipe included. MSL
   kernels 20-24 PASS (half/bf16/int8 × int4b/uint4b), 25 fails K=16, 26 fails cooperative format.
4. **Function constants / static extents** [M]: static extents change AIR arg metadata only
   (`extents<int,K,M>` vs `dextents<int,2>`), same external call; function constants emit
   `air.function_constants` + init ctor and branch survives in AIR (probe 32), while preprocessor
   macros eliminate the branch at compile time (probe 33). Host specialization APIs:
   `MTLFunctionConstantValues` + `MTL4SpecializedFunctionDescriptor` [S].
5. **bf16 accumulation** [S/M]: float destination lowers to separate `..._dv_f32` symbol; no
   header guarantee of f32 accumulation. `simdgroup_matrix` mixes result R/acc addend V types
   (`.v64f32.v64bf16...` for f32-acc). Runtime numeric probe still required.
6. **G16 ISA disassembly** [M]: `metal -c` emits LLVM IR bitcode; `metal-objdump` shows only
   LLVM IR/AIR metadata; `air-nt`/`applegpu-nt`/`metal-tt` fail with `AIRNTEmitObject`/`Assembly`
   not implemented in `wrapper-nt.dylib`. No offline ISA mnemonics, register or spill counts
   visible; use Xcode Metal Debugger capture at runtime [E].

## Next runtime probes recommended (only via ixprobe)
- Tiny cooperative fused epilogue correctness + dispatch with requiredThreadsPerThreadgroup
  (32N,1,1), interleaved vs equivalent separate-kernel launch; chain 2 matmuls (03/04) correctness.
- int4 host tensor creation with padded stride 256 int4 elements, known nibble bytes 0x21/0x43
  through half×int4b→float kernel; verify nibble order/signed two's complement and 128B alignment
  errors; measure W4A16 latency/TFLOPS.
- bf16 accumulation precision: long-K bf16×bf16→float vs bf16 dest vs f32 reference.
- Pipeline specialization via MTLFunctionConstantValues on probe 32 vs macro/archived variants.
