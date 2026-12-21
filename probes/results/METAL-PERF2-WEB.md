# GAP-METAL-PERF2-WEB — deeper Metal performance features for LLM inference on M4 Max (web + primary-source survey)

Status: **closed** (research only). No GPU/Metal execution, no benchmarks, no commits, no existing file edits.
Date: 2026-12-22. Predecessor: `probes/results/METAL-WEB.md` (GAP-METAL-WEB). This packet goes deeper on the
PERF2 candidate list in `probes/metal-undoc/GOAL-PERF2.md`.

Machine/toolchain context (for availability): Mac16,6 Apple M4 Max (40 GPU cores, Apple9), macOS 26.5.2
(25F84), Xcode 26.6, `xcrun metal` 32023.883, default MSL 4.0 (`__METAL_VERSION__ == 400`). Local SDK
headers read from `$(xcrun --show-sdk-path)/System/Library/Frameworks/...` (Xcode 26.6). No runtime/GPU work
was performed here; all third-party measurements are `[S]` (reported by source, not reproduced by us) unless
explicitly marked `[M]` and attributed to an existing local result in `probes/results/METAL-UNDOC.md` or
`probes/results/GPU.md`.

Tag legend:
- **[S]** verified in a primary source (Apple docs/WWDC/spec/SDK header/feature tables) or explicitly attributed
  third-party report. Third-party measured numbers are **not** independently reproduced; they stay `[S]` with
  the source named.
- **[M]** measured on this machine by our own harness. No new `[M]` numbers in this packet; quoted `[M]`
  numbers come from `METAL-UNDOC.md`/`GPU.md` and are marked as such.
- **[E]** estimate / inference from cited evidence.
- **[unverified]** not verified on this M4 Max (runtime untested, compile-only, single secondary report, or
  next-generation hardware).

---

## 0. Headline findings (delta vs METAL-WEB.md)

1. **On M4 Max, MPP `matmul2d` is a shader-core path, not a matrix accelerator; cooperative-tensor fusion is a
   modest, real win for cheap epilogues, not a prefill multiplier.** Rigel (M4 Max, macOS 27 beta): MPP fp16
   peaks 14.8 TFLOP/s at 2048³, only 1.05–1.21× tuned `simdgroup_matrix`, fp8 0.87–0.94× fp16; fusing
   bias+GELU into a `cooperative_tensor` destination wins **+12.9% at 1024³, +6.5% at 2048³** (and +20.3% at
   512³) vs decomposed GEMM→bias→GELU, while fused FlashAttention loses 3.6–9× at S≤8192. `[S]` Rigel.
   Our own `[M]` (METAL-UNDOC.md) agrees on throughput: MPP bf16×bf16→f32 15.16 TFLOP/s vs fp16 15.24 at 4096³.
2. **Stock frameworks deliberately avoid MPP on M4.** Current llama.cpp (0.6.0 / build 11429) logs
   `tensor API disabled for pre-M5 and pre-A19 devices` on M4; PR #16634 recorded M4/M4 Max "no significant
   difference" and gated the Tensor API to Apple10 (M5+/A19+). Its new M4-relevant win is **few-row 8×8
   simdgroup MMA** (PR #29869), not MPP: on a 16 GB M4 Mac mini, Qwen3.5-4B Q4_K_M batched decode 8 streams
   went 36.8→95.3 tok/s (2.59×), 4 streams 36.6→64.3 (1.76×), single stream unchanged. `[S]` llama.cpp #29869,
   #29570, #16634, Hack-Log M4 0.6.0 note. `[S]`
3. **MPP `int4b_format`/`uint4b_format` is right-operand-only, packed 2 codes/byte low-nibble-first, block
   size 32, and on M4 has no native low-precision throughput win.** Support: OS 26.4+/macOS 26.4 (`half`/
   `bfloat`/`int8_t`/`uint8_t` left × `int4b_format`/`uint4b_format` right → half/float/bfloat/int32).
   Packing gotchas: N (packed inner dim) must be a multiple of 128 for implied-stride `tensor_inline`, K a
   multiple of 32; element-wise `int4b_format` reads return unsigned `[0,15]`, not signed; MPP itself decodes
   signed correctly. M4 correctness was validated (cos-sim 1.0 on M4 Max, macOS 27, uniform half×int4b) `[S]`
   john-rocky; but **on M4 Pro, Helion reports MPP int8 matmul rounds the int32 accumulator past 2^24
   (accumulates through float before M5)** — a correctness hazard for exact/int8×int4 on M4. `[S]` Helion
   #4921 KNOWN_GAPS. Throughput on M5/M6: int8×int4b ≈1.5–1.8× fp16, half×int4 ≈1.0× fp16; on M4, expect
   unpack overhead, not acceleration. `[S]` Precisit, scratchy #118, Helion #4901.
4. **Metal 4 host submission remains the best safe practical lever, and the deeper rules are now clearer.**
   Argument tables are snapshotted at each dispatch and may be mutated between dispatches; use one table per
   encoding thread for parallel encode. One allocator per simultaneously open command buffer; allocators are
   not thread-safe; reset only after all GPU work from that allocator completes. Pipelined ring (tmc M4 Max):
   sync step p50 337.4→206.1 µs, p99 596.6→348.8 µs, encode 74.2→51.2 µs, but pipelined 72.7→71.5 µs (GPU
   time, not host, is the floor); allocator flat at 582,256 B over 200 resets. `[S]` tmc. Our `[M]` 8-dispatch
   sync step 142.1→71.0 µs (2.00×). `[M]` METAL-UNDOC.md.
5. **Barrier/visibility traps are sharper than the docs imply.** Fences (`updateFence`/`waitForFence`) between
   two dispatches **inside one MTL4 compute encoder do not order them** (M5 Max: deterministic all-zero
   logits); fences order across encoder boundaries only. `MTL4VisibilityOptionNone` (execution-only) beat
   `Device` on M5 decode (TPOT 9.8/14.7/19.0 vs 10.1/15.6/20.9 ms at conc 1/2/4), but Apple says `None` is
   only for no-data dependencies and `Device` is the default for write→read; treat `None` on dependent
   dispatches as an unguaranteed optimization requiring bit-exact validation on M4 Max. `[S]` scratchy commit
   8822b93, Apple Game Porting Toolkit synchronization skill. Independent dispatches in one encoder overlap
   **7.0×** (74.38 µs no barriers vs 520.29 µs barrier-serialized) `[S]` tmc dispatch-profiler; MTL4 dispatch
   costs 1.66 µs, 3.5 µs with Dispatch→Dispatch barrier `[S]` scratchy M5.
6. **Zero-copy `bytesNoCopy`/mmap is a real cold-start win only when pages are warm or prefaulted; cold mmap
   pages can be much slower than an explicit copy.** M4 Air: GPU reads CPU-written `bytesNoCopy` memory at
   106.0 GB/s vs 106.3 GB/s GPU-warm (0.997), while `memcpy` is 48.9 GB/s `[S]` hiraditya. M4 Max 128 GB
   (ds4): zerocopy+flush K=4 is 69.3 ms/layer vs memcpy+sync 120.8 ms, but on a real 512-token prefill cold
   `bytesNoCopy` pages serialized GPU page faults and ran **2.82 tok/s vs 17.5 tok/s CPU NEON (6× slower)**;
   pre-resident phases reached 125 tok/s at 16k. `[S]` antirez/ds4 #172. Critical hardware trap: AGX GPU caches
   are **not coherent across two distinct `MTLBuffer` VAs aliasing the same physical pages** (M4 Max testing:
   60–64/64 stale reads vs 0/64 on one `MTLBuffer`); wrap each canonical slab once and pass offsets. `[S]`
   MetalWatch UMA guide.
7. **bf16 is native and ~fp16 speed on M4 MPP (`[M]` 15.16 vs 15.24 TFLOP/s at 4096³), but implicit
   float→bfloat casts have compiler bugs.** MSL spec: float→bfloat rounds ties-to-even, bfloat→float is
   lossless, bfloat arithmetic correctly rounded (denormals may flush); MSL 4.1 adds `-fmetal-rtz-fp-conversion`.
   Helion reports Metal miscompiles some float→bfloat casts in fragment kernels as half conversions (1.0 reads
   as 2^-7; 8/120 configs on 8×8 atom, 23/120 on 16×16) and turns some scalar/0-dim casts into 0 when also read
   as float (2080/4096 elements wrong); workaround is explicit integer RTNE rounding. `[S]` Helion #4878,
   #4714. MPP accumulates in ≥fp32 (Rigel hostile K=128 cell; `[S]`), but no direct M4 MPP bf16-vs-float64
   accuracy sweep was found — probe.
8. **Static extents/function constants/`requiredThreadsPerThreadgroup` are real codegen controls, with a
   correctness trap.** Static slice extents skip bounds checks (Apple MPP guide; MLX `align_M/N/K` function
   constants; llama.cpp mask constants) but **a static slice on a partial edge is treated as in-bounds and can
   page-fault** (scratchy M5: small-M tests passed, real shape page-faulted); use `dynamic_extent` on any edge
   that can be partial. Cooperative-tensor kernels need the Metal 4 pipeline path with
   `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup`; legacy `newComputePipelineStateWithFunction:`
   silently mis-dispatched on M5 Max (Tungsten). No measured M4 codegen speedup number found — `[unverified]`.
9. **G16 disassembly is now practical without private tools.** `xLPMG/agx-disassembler` is a pure-Python AGX3
   disassembler for Apple9 slices (`applegpu_g16s` M4 Max verified on hardware, including MPP kernels; CFG,
   loops, register pressure, stall analysis); `xcrun metal-objdump -d` / `air-objdump` inspect AIR/reflection;
   `xcrun metal-tt` emits offline `applegpu_*` slices; `computer-graphics-tools/metal-perf` wraps Xcode 27
   `gpucapture`/`gpudebug`/`metal-objdump`/`metal-tt` for static occupancy/code-size/line attribution.
   `dougallj/applegpu` covers G13 (M1), not G16 decode. `[S]` agx-disassembler, metal-perf, Metal.jl docs.
10. **Undocumented `simdgroup_async_copy` still exists in the M4 backend via hand-written LLVM IR, but is
    experimental and slower than manual loads for raw bandwidth.** Frontend blocks `air.*` asm labels; new
    `air.async_wg_copy` is unlowered on M4 (PSO creation fails); wrong 1D argument shape silently lowers to a
    no-op. Working 2D 12-arg IR path on M4: async copy caps ~950 GB/s and 4.7 µs minimum round-trip vs manual
    cooperative `float4` load peaking 1454 GB/s at 16 KB; 8 simdgroups ~6× faster than 1; useful only for
    overlap with matmul, not raw throughput. `[S]` Subho (May 2026), M4/Xcode 26.4.
11. **Metal 4.1 (fp8/fp4/int2, E8M0 scale planes, relaxed barriers, persistent kernels) is macOS 27 + Xcode
    27 only, not macOS 26.5.2.** Xcode 26.5/26.6 emit MSL 4.0; a 4.1 library refuses to load on macOS 26.5.
    On M4 Max, fp8 `matmul2d` is 0.87–0.94× fp16 (emulated on shader cores); M5 adds the real integer/FP8
    lanes. `MTLTensor` scale planes accept only `metal_fp8_ue8m0_format` with block `(32,1)` and require the
    scaled right operand transposed; arbitrary fp16 block-32 scales are not accepted (WWDC26 330; john-rocky
    header asserts). `[S]` Rigel, scratchy #118, Precisit, john-rocky, WWDC26 330.
12. **`MTL4CounterHeap` is the timing path on macOS 26; legacy `MTLCounterSampleBuffer` can return zeros/races.**
    M4 Max: MTL4 precise timestamps add **+4.121 µs/sample** (33 samples 520.29 µs vs 2-sample 392.54 µs),
    Metal 3 adds +1.861 µs/sample; `Relaxed` is lowest overhead but may sample at encoder boundaries; GPU
    resolve runs in `MTLStageBlit`; CPU resolve needs GPU completion; invalidated entries read 0. `[S]` tmc
    dispatch-profiler, wgpu #9414, local `MTL4Counters.h`.
13. **`MTL4PipelineDataSetSerializer`/`MTL4Archive` is a large cold-start win but has sharp runtime limits.**
    M4 Max 16 kernels fresh process: legacy archive 1.377 s→9.11 ms (151×), MTL4 serializer+archive 2.39 ms
    (184.6×), 223.6 KiB, bit-identical `[S]` tmc; our `[M]` 16 heavy kernels 134.67 ms→0.83 ms (~162×),
    archive 541,616 B; trivial 64 kernels only ~1.1× `[M]` METAL-UNDOC.md. Pitfalls: concurrent capture into one
    serializer crashes (FB25478288, still on macOS 27.2/Xcode 27.2; lock per stage function + wait before
    flush); legacy `MTLBinaryArchive` >2 GiB serialization wrap crash (iCube #249; bound archive size); oversized
    consolidation returns `MDB_MAP_FULL` and loses the period's pipelines (nxnative #1805); Metal maps the
    whole archive into RAM on open (mullion #623: 395 files = 1.9 GB RAM, 2.7 s; cap open archives); archives
    can miss on OS/GPU mismatch, so always keep a compile fallback. `[S]`

---

## 1. MPP cooperative_tensor fusion/chaining (priority 1)

### 1.1 API and hard constraints

Primary: MSL 4.1 §2.22.3/§7.2.1, `MPPTensorOpsMatMul2d.h` + `__impl/MPPTensorOpsMatMul2dImpl.h`, Apple MPP
Programming Guide (2026-03-16), WWDC26 330, Apple AI Guide Part 11.1/11.2 (header-verified), Tech Talk 111432.

- **Capability ladder:** TensorOps `matmul2d` + cooperative **destination** since macOS 26.0; `bfloat` tensor
  types 26.1; cooperative tensors as **matmul inputs** since 26.3; 4-bit/8-bit integer tensor types 26.4
  (Tech Talk 111432; WWDC26 330 says 26.4 for 4/8-bit). Headers in Xcode 26.6 gate a block on deployment
  target ≥26.2 (`__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2`). `[S]` local header, WWDC26 330.
- **All three operands may be cooperative tensors.** `run(left, right, destination)` accepts
  `tensor` or `cooperative_tensor` independently; MLX NAX (`steel/gemm/nax.h`) runs all three cooperative.
  `[S]` hbmartin guide (header-verified), MLX source.
- **Cooperative input conversion** (`get_left_input_cooperative_tensor(src)` /
  `get_right_input_cooperative_tensor(src)`): source must be a **matmul2d destination** cooperative tensor,
  **single SIMD group** (`execution_simdgroup`, not `execution_simdgroups<N>`), rank 2, `int` index/coord
  type, **static K** (no `dynamic_extent`/`dynamic_length_v<int>`), **no transpose** on consuming descriptor,
  matching shape. Runtime guard `is_compatible_as_left_input` / `is_compatible_as_right_input` (layout may
  differ by dtype/device); if false, fall back to store→threadgroup memory→reload (or `get_*` no-arg + load).
  The conversion cost when layouts differ is unmeasured; when they coincide it should be a register handoff
  `[unverified]`. `[S]` local headers/impl static_asserts, Apple AI Guide 11.2, WWDC26 330.
- **Reductions:** `reduce_rows`/`reduce_columns` are free functions in `mpp::tensor_ops`, require both operands
  cooperative, same element type, single-simdgroup scope (lastowl: `execution_simdgroups<1>` static_assert
  blocks SG=4 attention kernels). **Silent bug: default identity is always `sum_identity` (0) regardless of
  `op`**, so `reduce_rows(src,dst,max)` clamps negative maxima to 0; pass
  `reduction_operation_identity<T>::max_identity` (`lowest()`, not `-inf`) explicitly. `map_iterator` is a
  member of `metal::cooperative_tensor`, SFINAE-gated; guard with `is_iterator_compatible`. `[S]` Apple AI
  Guide 11.1 §7, header-verified; lastowl PERFORMANCE.md.

### 1.2 Measured gains (all third-party `[S]`, not reproduced)

| Source / hardware | Finding |
|---|---|
| **Rigel** — M4 Max 40c, macOS 27.0 beta, Xcode 27, R=300 | Bare GEMM through cooperative destination matches host-bound MTLTensor path (no per-contraction round trip to skip). Epilogue fusion (bias+GELU in-register on recovered fragment layout): **+20.3% at 512³, +12.9% at 1024³, +6.5% at 2048³**; one fused op (GEMM+bias) +16.5%/+7.5%/+3%. Shrinks as O(n³) compute dominates O(n²) epilogue traffic. Attention negative: scalar FlashAttention ~9× slower than decomposed; matrix-unit and split-K FlashAttention still **3.6–5× slower** at S≤8192 (overhead-bound by small tiles/barriers; M4 UMA bandwidth makes S×S round trip cheap). `[S]` https://arxiv.org/abs/2606.12765 |
| **Helion #4921** — M5 Max (M4 Pro layout test), macOS 27 | Keeping MPP result row values in registers through row reductions (attention T=8, 64K keys, 32×128, 4 SG): **17→6 barriers/kernel, threadgroup memory 25→18 KB**, fast_math folds **219.4→214.8 µs** (medians of two runs). Probes destination layout per device; on M4 Pro a 16×32 op keeps rows in registers. Also documents M4 Pro MPP int8 accumulator rounding past 2^24 (see §2.4). `[S]` https://github.com/pytorch/helion/pull/4921 |
| **Helion #4922** — M5 Max | Removing MPP barriers that order no threadgroup write (invariant staged Q, no writes since last barrier, early P staging): attention **6→3 barriers per key step**; with row values in registers **227 µs vs 233 µs** same run. `[S]` https://github.com/pytorch/helion/pull/4922 |
| **Helion #4885** — M4 Max | Per-tile completion of `hl.barrier()` phases in one launch: split-K attention over 512 slots (8 query rows) **18.0 µs/call vs 22.2 µs ticketed vs 18.3 µs two-launch**. MPP result read by later phase keeps element-loop store (staged store cost 8 µs of 60); four lane loads of handed-on buffer become one coherent vector load (9 µs of 75). `[S]` https://github.com/pytorch/helion/pull/4885 |
| **llama.cpp #20962** — M5 Max 40c | Splitting MPP `kernel_mul_mm` from legacy simdgroup, tile 64×128, B read directly from device (no threadgroup staging), cooperative-tensor multidim-index direct stores, threadgroup only for dequantized A: geomean **+26.4%** prefill; DeepSeek-8B-f16 +80.6%, L2-7B-Q6_K +46.9%, TL-Q4_0 +6.8%. Perplexity unchanged (M5 Max: F16 5.7962→5.7966, Q4_0 5.9618→5.9622). Text generation unchanged. `[S]` https://github.com/ggml-org/llama.cpp/pull/20962 |
| **lastowl mtlattn** — M4 Mac mini (10c) / M5 Pro | MPP attention forward runs on M4 (~1.9 TF vs ~10.5 TF M5 Pro). Dead ends: `reduce_rows` blocked by single-SG static_assert for SG=4; cooperative-tensor O accumulator `[64,128]` fp32 numerically correct but **~10× slower** (≈128 regs/thread collapses occupancy); register-resident softmax 3× slower; TM=32 vs TM=16 loses occupancy (25 KB vs 12.6 KB threadgroup). `[S]` https://github.com/lastowl/mtlattn/blob/main/docs/PERFORMANCE.md |
| **MLX NAX** — M5+ | `steel/gemm/nax.h` uses `matmul2d_descriptor(16,32,16, ..., relaxed_precision=true, multiply_accumulate)` with all three cooperative operands; hardcodes `kElemsPerFrag` linearisation (works, not contractual); no `is_valid_element` guard. `[S]` Apple AI Guide 11.1 §6.7 |

### 1.3 Pitfalls / correctness issues

- **Device-specific opaque layout.** Spec says cooperative layout is device-specific; Rigel recovered M4 Max
  8×8 base fragment (per-lane capacity `2(M/8)(N/8)`, lane owns two vertically adjacent rows of one column of
  its quadrant, input A/B share the same swizzle) on Metal 4.1/macOS 27. scratchy #118 gates its `matmul2d`
  lowering on M5+ because on M4 "is emulated and gives a wrong layout" for its tape's assumptions; Helion
  models only M5 Max and M4 Pro layouts. **Always query layout on device (`get_capacity`,
  `is_valid_element`, `get_multidimensional_index`, `is_compatible_as_*_input`) rather than hardcoding.** `[S]`
- **`tensor_inline` is contiguous-only.** Rigel: `tensor_inline.slice()` did not offset reads in their version
  (only (0,0) tile correct); full tiled GEMM required contiguous-tile `nt` layout (pre-transposed B, C written
  tile-contiguously). Tungsten found Apple's example uses extents `(innermost, outermost)` and slice order
  `(innermost_off, outermost_off)`; row-major reading silently mis-tiles. `[S]` Rigel, Tungsten.
- **`requiredThreadsPerThreadgroup` mandatory for cooperative kernels via MTL4 path.** Tungsten M5 Max:
  legacy `newComputePipelineStateWithFunction:` silently mis-dispatched cooperative-tensor kernels; building
  via `MTL4Compiler` + `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup = 128` fixed it. `[S]`
  https://tungsten-lang.org/articles/metal4-matmul2d-on-m5-max
- **Static slices skip bounds checks.** `slice<A,B>` with static extents is treated in-bounds; a partial edge
  reads/writes past the row and can page-fault. Use `dynamic_extent` on edges that can be partial. `[S]`
  scratchy #118, Apple MPP guide.
- **`reduce_rows` identity default bug** (see §1.1) and masked-element reads return a default value; check
  `is_valid_element` when capacity exceeds your fragment size. `[S]` Apple AI Guide 11.1.
- **MMA output overwrite/mode semantics:** `matmul2d_descriptor` default mode is `multiply` (not accumulate);
  `multiply_accumulate` adds into preloaded destination. Apple's header comment says C must be zeroed for
  accumulate usage. `[S]` MSL 4.1 Table 7.5, header example.
- **Batching/chaining multiple matmuls in one kernel helps only when intermediates stay small enough for
  registers.** Rigel's fused attention negative result and lastowl's 10× O-accumulator regression show
  occupancy collapse dominates once cooperative tensors hold large fp32 tiles.

### 1.4 M4 Max verdict

MPP cooperative fusion is **not a broad prefill lever on M4 Max** (no neural accelerator; MPP ≈ simdgroup
throughput `[S]` Rigel, `[M]` GPU-04/METAL-UNDOC). It is a **modest, targeted win** for (a) epilogue fusion on
GEMMs already using MPP (+6.5–12.9% in-cache `[S]` Rigel; smaller at large K) and (b) avoiding threadgroup
round trips for custom dequant/softmax in custom kernels, if layouts are probed and barriers minimized
(Helion #4921/#4922). Stock llama.cpp disables Tensor API on M4; MLX uses its simdgroup/steel path on M4.
Expected inference value on our M4 Max: **prefill only, low single-digit to low-double-digit % in the best
cache-resident case; decode unaffected.** Safety: medium-low due opaque layout, reduce_rows identity trap,
static-slice OOB, int8 accumulator precision on M4, and requiredThreadsPerThreadgroup/MTL4Compiler path.

---

## 2. MPP `int4b_format` / `uint4b_format` quantized matmul (priority 2)

### 2.1 Support and availability

- **Header table (local Xcode 26.6, macOS 26.5 SDK)** lists: `half × int4b_format → half|float`,
  `half × uint4b_format → half|float`, `int8_t × int4b_format → int32_t`, `uint8_t × uint4b_format → int32_t`,
  `bfloat × int4b_format|uint4b_format → bfloat|float`. **4-bit is right-operand-only; no int4×int4, no
  int4×half.** No scale argument in the signature; scales/zero-points must be applied outside or via
  cooperative-tensor dequant. `[S]` local `MPPTensorOpsMatMul2d.h` lines 52–61; MSL 4.1 Table 7.3.
- **Local MTLTensor:** `MTLTensorDataTypeInt4`/`UInt4` available macOS 26.4+ (`MTLTensor.h`). Local
  `MPPTensorOpsMatMul2d.h` has no 27.0 deployment gate on `int4b_format`; prior local compile of
  `tensor<device int4b_format,...>` with `-std=metal4.0` succeeded rc=0 `[S]` METAL-WEB.md. **Conflict:**
  Helion #4901 (Dec 2026, Xcode 27 / macOS 27) reports "MPP's headers gate the formats on a deployment target
  of 27.0, and macOS 26's compiler has no `int4b_format`"; their M2 macOS 26 CI skips 4-bit tests. Likely a
  toolchain/SDK-version difference; on our Xcode 26.6 toolchain the compile gate passes `[S]` local header +
  prior compile, runtime `[unverified]`. `[S]` Helion #4901.
- **Validation on M4 Max (macOS 27.0, coreai `.aimodel`):** `half × int4b_format → half` uniform (no scales)
  ran with cos-sim 1.000000 vs torch dequant reference; `half × int8_t` also 1.000000. `[S]` john-rocky
  `tensorops-quantized-kernels.md` (2026-07-01).
- **Tensor limits (spec/feature tables):** 4-bit block size 32 elements, minimum 2 elements per get/set,
  row stride 256 elements (128 bytes), slice alignment 2 elements, buffer offset 128 bytes; MTLTensor
  sub-byte strides for i≥1 aligned to 128 bytes; ML usage stride[1] aligned 64 bytes and contiguous for
  rank>2. `[S]` MSL 4.1 §2.21/Table 2.24, `MTLTensor.h`, METAL-WEB.md.
- **Not a native accelerator path on M4:** MPP runs on shader cores (Rigel); no M4 evidence of int4 speedup.

### 2.2 Host packing and `MTLTensor` int4

- **Packing convention (matches MPP):** two 4-bit codes per byte along the unit-stride dim, **low nibble =
  even linear index**, signed values two's-complement 4-bit. Example: `byte = (v[2i]&0xF) | ((v[2i+1]&0xF)<<4)`
  for C-order flatten `[K,N]` with N fastest. `[S]` Helion #4901, john-rocky.
- **Host `MTLTensor`:** create `MTLTensorDescriptor` with `dataType = MTLTensorDataTypeInt4/UInt4`,
  `dimensions` in elements (innermost first), explicit `strides` in elements; sub-byte row stride must be
  128-byte aligned (256 int4 elements); buffer offset 128 bytes; use `[MTLBuffer makeTensorWithDescriptor:offset:]`
  (buffer-backed zero-copy) or device `newTensorWithDescriptor:error:` (opaque layout). `replaceSlice...`/
  `getBytes...` exist for CPU copies; strides must be monotone and ≥ prior extent. `[S]` local `MTLTensor.h`,
  MSL/feature tables.
- **Shader-side `tensor_inline` from packed bytes:** `int4b_format`'s `data_handle_type` is `device uchar*`, so
  you can reinterpret a packed uint8 buffer without a cast:
  `tensor<device metal::int4b_format, dextents<int,2>, tensor_inline> Wi(wptr, dextents<int,2>(N,K));`.
  `[S]` john-rocky (validated cos-sim 1.0).
- **Gotchas:**
  - **Element read is unsigned.** `(int)Wi[n,k]` returns `[0,15]` even for `int4b_format`; `matmul2d` itself
    decodes signed correctly. If you read codes manually, sign-extend packed bytes yourself. `[S]` john-rocky.
  - **N must be multiple of 128** when using implied packed strides (`tensor_inline`); cos=1.0 at
    N∈{128,256,384,512}, garbage at N∈{64,96,160,192,224,352}. K must be multiple of 32 (sub-byte block
    rule); M tested multiples of 64. Pad N or supply explicit strides. `[S]` john-rocky.
  - **Helion `_nibble_view` conditions:** K tile multiple of 32, K loop starts at even k, static K extent,
    no size-1 dim, right operand `[K,N]` or transposed `[N,K]` with K unit stride; signed codes
    `((c ^ 8) - 8)`, unsigned `c`; else falls back to staged dequant. `[S]` Helion #4901.
  - **Arbitrary fp16 scales:** native blockwise scale planes are E8M0-only (macOS 27), so uniform int4b +
    manual per-block scale (e.g. dequant a [32,32] tile to threadgroup half and run half×half MPP) is the
    macOS 26-compatible path; validated cos-sim 1.0 on real LLaDA shapes. `[S]` john-rocky.
  - **MLX unsigned codes:** int8 pairs only with signed int4; MLX affine codes are unsigned and need
    `^0x88` repack plus bias fold for int8×int4 on M5 (scratchy #118 / #121). `uint8 × uint4` exists but
    activations are signed in that path. `[S]` scratchy #118.

### 2.3 Throughput evidence

| Source / hardware | Numbers |
|---|---|
| **Precisit** — M5 Air, M5 Max, M6; M×K×N=2048×4096×4096 best-tile burst probes | Relative to same-script fp16×fp16: int8×int8 **2.03/1.87/1.98×**; int8×int4b **1.76/1.53/1.73×**; half×int4b ≈ f16 on M5 (scratchy). Table 1/2. Not model speedups; denominator is probe fp16. `[S]` https://precisit.com/en/blog/apple-matrix-formats/ |
| **scratchy #118** — base M5, macOS 27, operands resident | f16×f16 16.3–16.6 TF; int8×int8 31–33 TOPS (2.0×); int8×int4 25.5–29 TOPS (~1.7×); uint8×uint4 24.5–26.2 TOPS (~1.5×); **half×int4 ~16.0–16.5 TF (1.0×, in-hardware decode)**; int8×int2 25.7–27.4 TOPS (~1.6×); fp8×fp8 16.4 TF (1.0×); fp4×fp4 12.9–13.5 TF (0.8×). Native-int4 prototype with half activations 13.1 TF vs existing `affine_qmm_t_nax` 12.7–14.3 TF — "little to gain". `[S]` https://github.com/AI-native-Systems-Research/scratchy/issues/118 |
| **Helion #4901** — M5 Max | 4-bit 39936×6656 layer at 256 rows/256-wide groups (synthetic, activation quant): W4A8 **1888→1752 µs** with packed-code view vs 1698 µs hand-written MPP; W4A16 raw unsigned codes **2820→2491 µs**. MSL unchanged; 179 cells. `[S]` https://github.com/pytorch/helion/pull/4901 |
| **Precisit model-level** — Qwen3-8B, M5/M6 | W8A8 prefill ~1.4–2.0× stock 4-bit (declared 2× gate missed); staged int8 4-bit → 1.389× M6 / 1.461× M5 Air prefill, worst PPL upper +0.92%; FP8 staging MXFP4 1.421× M6, worst +0.776%; decode within ~1% / bit-identical. `[S]` Precisit. |
| **john-rocky A19 negative** — iPhone 17 Pro, OS27 | Custom matmul2d 64×32×4 naive ~3 TF vs coreai MPSGraph default 5–6.3 TF at LLaDA FFN shapes (2.1× slower at M=256); bigger 128×64 tile peak 5.4 TF with high variance. Int4 uniform correctness validated but speed not; existing int4 path already 6.7 TF. `[S]` john-rocky. |
| **lastowl** — M4 Mac mini / M5 Pro | Claims "int4 has no native `matmul2d` operand" (apparently missed right-operand `int4b_format`); measured int8 attention on M5 caps ~1.3× ceiling, parked. `[S]` lastowl. |

### 2.4 Accuracy / correctness

- **M4 accumulator precision hazard:** Helion #4921 (Dec 2026) records KNOWN_GAPS
  `metal-mpp-int8-accumulates-through-float-before-m5`: on an **M4 Pro**, MPP int8 matmul rounds the int32
  accumulator past 2^24 (accumulates through float before M5). This directly threatens exact/int8×int4
  accumulations on M4 Max. `[S]` Helion #4921.
- **Input-format pairing:** signed int4 with half/bfloat/int8; unsigned uint4 with half/bfloat/uint8.
  Mixing unsigned codes with signed left operand falls back / is invalid. `[S]` header table, Helion #4901.
- **Quality reference (not int4b MPP):** Precisit Qwen3-8B worst PPL increase vs bf16: stock 4-bit +9.81%,
  W8A8 +3.57%, plain FP8 +1.65%, FP8+bf16-tail +0.71%, stock MXFP8 +0.75%. Weight-only int8 diagnostic had
  no meaningful PPL cost; activation quantization was the constraint. `[S]` Precisit.
- **Output rounding dominates fp16/bf16 errors** in PyTorch MPS gist (M4 Max, 48 correctness cases; fp16/bf16
  errors unchanged by split-K, dominated by rounding the output). `[S]` https://gist.github.com/SrihariSr/f8119cd70be1e4d4c9c8a0b5bf483edb

### 2.5 Verdict

`int4b_format`/`uint4b_format` on M4 Max is a **memory-footprint / capability feature, not a speed feature**
unless a kernel is already using MPP and wants to avoid staging dequantized weights. Expected throughput on
M4 ≈ fp16 MPP (unpack/convert on shader cores; no low-precision lane), with real exactness risk from the
float-mediated int32 accumulator >2^24 and strict packing/alignment rules (N%128, K%32, low-nibble-first,
offset 128 B, 128-byte stride). Value low-medium for custom quantized prefill; safety low. Probe correctness
and speed before use; do not use for exact mode without a bitwise gate against the CPU twin.

---

## 3. Metal 4 host submission deeper (priority 3)

Primary: local `MTL4ArgumentTable.h`, `MTL4CommandAllocator.h`, `MTL4CommandQueue.h`, `MTL4CommitFeedback.h`,
Apple Game Porting Toolkit 4 skills (`translating-to-metal4-api`, `managing-metal4-synchronization`), WWDC25
205/254, tmc `metal4-ml-compute`/`x/metal4`, scratchy #118 + commit 8822b93, MetalWatch runtime guide, nvnative.

### 3.1 Argument tables

- **Semantics:** bindings by `MTLGPUAddress` (`setAddress:atIndex:`) for buffers, or `MTLResourceID`
  (`setResource:atBufferIndex:`, `setTexture:atIndex:`, `setSamplerState:atIndex:`) for tensors/accel/textures/
  samplers. `maxBufferBindCount` max 31, `maxTextureBindCount` max 128, `maxSamplerStateBindCount` max 16.
  `initializeBindings` defaults **false** (unbound slots not initialized; set true for deterministic reads).
  `[S]` local header, Apple GPT skill.
- **Snapshot + live mutation:** Metal snapshots the table at each draw/dispatch call; after `setArgumentTable`,
  subsequent `setAddress`/`setTexture` calls are visible at draw time (live mutable reference) — you can
  mutate bindings between dispatches without recreating the table. It does **not** retain resources or make
  them resident; bound resources must stay alive and in a residency set. `[S]` Apple GPT `translating-to-metal4-api`.
- **Parallel encode:** use **one argument table per encoding thread** (e.g. sized to max bind counts) so
  concurrent threads do not race on table mutation; pre-populate per-shape/per-ping-pong tables as tmc does
  (rms/silu tables for both buffer polarities). `[S]` Apple GPT skill, tmc `runner.go`.
- **Validation errors:** missing `setArgumentTable`; table too small; unbound index never set; null buffer
  address. `[S]` Apple GPT skill.

### 3.2 Allocators, parallel encode, pipelined commit loops

- **Rules:** `MTL4CommandBuffer` created from device (reusable); `beginCommandBufferWithAllocator:` /
  `endCommandBuffer`; one allocator per simultaneously open command buffer; allocator not thread-safe; reset
  only after **all** command buffers using it complete on GPU; command buffers do not retain resources;
  `commit:count:` order matters (especially suspend/resume render passes); commit options not thread-safe
  (external sync if shared); `MTL4CommandQueue` supports up to 32 unique residency sets; feedback handlers run
  on `feedbackQueue` (serial dispatch queue if set) and are `Sendable`. `[S]` local headers, Apple GPT skills.
- **M4 Max measured (tmc `metal4-ml-compute`, macOS 26.6.2, 8 dispatches/step, N=200, warmup=20):**
  - sync p50 **337.4→206.1 µs** (1.64×), p95 444.0→303.2, p99 **596.6→348.8 µs** (1.71×); encode mean
    **74.2→51.2 µs** (1.45×). `[S]`
  - pipelined: Metal 3 72.7 µs vs MTL4 3-allocator ring **71.5 µs** (essentially GPU-bound; host encode
    68.8→50.1 µs). `[S]`
  - allocator flat: sync 582,256 B→582,256 B over 200 resets; ring 1,746,768 B flat. `[S]`
  - bit-identical Metal 3 vs Metal 4 (max_abs 0.0); vs CPU 2.38e-7. `[S]`
- **Our `[M]` (METAL-UNDOC.md):** empty one-dispatch commit→complete p50 classic 100.0 µs vs MTL4 64.0 µs
  (1.56×); 8-dispatch sync step classic 142.1 µs vs MTL4 71.0 µs (2.00×). `[M]`
- **Pipelined loop shape (tmc `AllocatorPool`):** ring of 3 `(allocator, commandBuffer)` slots + one
  `MTLSharedEvent`; acquire waits only when reusing a slot whose `lastSignal` is still in flight; commit
  signals event with monotonic value; drain waits last value. `[S]` tmc `x/metal4/pool.go`.
- **Batch/fuse is worth more than micro-tuning commits:** ZINC M4 Max 40c (Qwen3.5-35B-A3B Q4_K_XL) cut
  command-buffer commits per decode run from **21,141 (81/decode step) to 261 (1 step)** by GPU routing +
  batched MoE dispatch, decode ~20→~30 tok/s (later 35.6 tok/s) — no kernel change. `[S]` zolotukhin.ai.
  tmc `icb-decode-graph` (M4 Max): CPU encode 1633.65→61.48 µs/step (26.6×) with ICB replay, GPU counter
  **worse** 679.6→840.8 µs, wall 7969→2239 µs (3.56×), bit-exact — host encode savings don't always reduce
  GPU time. `[S]` tmc (from METAL-WEB.md).

### 3.3 Barriers, visibility, overlap measurements

- **Visibility options:** `None` = execution barrier only, no cache flush (read-to-read / no data through
  memory); `Device` = flush to GPU device coherence point (write→read, write→write; default recommended);
  `ResourceAlias` = when multiple virtual addresses simultaneously back the same physical address (placement
  sparse; may flush to system coherence point on some hardware, heavier than Device). Apple skill says do
  **not** use `ResourceAlias` for ordinary placement-heap aliasing where two resources share offset range
  across non-overlapping lifetimes — `Device` is sufficient there. `[S]` Apple GPT sync skill, Apple docs.
  Conflict: MetalWatch reports M4 mismatches 292/292 with `Device` alone on aliased VA/placement heap → 0
  with `ResourceAlias|Device`, and says MUST use both for aliased VA/placement heap. Resolve by probing on
  M4 Max with bitwise compare. `[S]` MetalWatch UMA guide.
- **Barriers order work, not other barriers.** Two barriers sharing a stage do not compose unless work in
  that stage runs between them (Apple docs example: dispatch→blit barrier then blit→dispatch barrier does not
  order dispatch→dispatch if no blit work ran). `[S]` Apple docs `barrier(afterStages:beforeQueueStages:)`.
- **Fences vs barriers:** `MTLFence` works only within the same command queue; `updateFence:afterEncoderStages:`
  / `waitForFence:beforeEncoderStages:` are point-to-point between encoders. **Within one MTL4 compute
  encoder, a fence pair does NOT order two dispatches** — M5 Max measured deterministic all-zero logits; stage
  barrier is the only in-encoder producer→consumer mechanism. `[S]` scratchy commit 8822b93.
- **No-barrier overlap (M4 Max, tmc `dispatch-profiler`, 32-dispatch synthetic transformer micro-layer):**
  Metal 3 concurrent/serial overlap **5.07×** (74.79 µs vs 378.88 µs); Metal 4 no inter-dispatch barriers
  **74.38 µs vs barrier-serialized 520.29 µs (7.00×)**; per-stage medians 12–20 µs. `[S]` tmc. MTL4 dispatch
  cost on M5: **1.66 µs**, **3.5 µs with Dispatch→Dispatch barrier**; a spin-grid barrier costs 1.9–5 µs/phase
  and persistent megakernels failed on base M5 (recommendedPersistentThreadgroupsPerGrid=0, atomic_wait
  pipeline creation fails). `[S]` scratchy #118.
- **`None` vs `Device` speed:** scratchy M5 decode gemma-4-26b, conc 1/2/4 TPOT: `None` 9.8/14.7/19.0 ms vs
  `Device` 10.1/15.6/20.9 ms; they use `None` for intra-tape barriers but `Device` for the final cross-boundary
  argmax (last store may live in L2 only). `[S]` commit 8822b93. Apple docs still say `Device` for
  write→read; this is an empirical, unguaranteed optimization — validate bit-exact on M4 Max.
- **MSL 4.1 relaxed threadgroup barrier:** `threadgroup_barrier(flags, memory_order_relaxed)` is **1.76×
  cheaper** in a barrier-heavy loop but orders no memory (only valid when no data passes); acq_rel costs same
  as seq_cst. Needs MSL 4.1/macOS 27; audit each site. `[S]` scratchy #118.
- **Intra-encoder staging cost examples (Helion):** MPP staged store 8 µs of 60; four lane loads → one vector
  load 9 µs of 75; per-tile completion 18.0 vs 22.2 µs (M4 Max). `[S]` Helion #4885.

### 3.4 `MTL4CommitFeedback` and error handling

- **API:** `MTL4CommitOptions addFeedbackHandler:`; callback `MTL4CommitFeedback` has nullable `error`,
  `GPUStartTime`, `GPUEndTime` (host time seconds, debug information). `MTL4CommitOptions` is not thread-safe;
  synchronize if shared. `feedbackQueue` on `MTL4CommandQueueDescriptor` routes callbacks; default internal
  dispatch queue. `[S]` local `MTL4CommitFeedback.h`, `MTL4CommandQueue.h`, Apple docs.
- **Use:** coarse GPU wall span, async fault latch, allocator-reuse ticket (nvnative keeps newest ticket its
  commit feedback reported for each allocator before reset; a display-link path reset an allocator early and
  produced black frames/page-fault on M6). Not per-kernel timing. `[S]` nvnative docs (frame-rate reference).
- **Error enum collision:** `MTL4CommandQueueError` is `None=0, Timeout=1, NotPermitted=2, OutOfMemory=3,
  DeviceRemoved=4, AccessRevoked=5, Internal=6` — **no PageFault case**; a BIF0 page fault surfaces as
  `.internal` (6). Check `error.domain` before mapping codes. `AccessRevoked` = too many timeouts/hangs, fatal.
  `[S]` local `MTL4CommandQueue.h`, MetalWatch darwin-io-tdp-runtime guide.
- **Overhead:** no independent microbenchmark of `MTL4CommitFeedback` callback overhead found; prior sushi
  A/B bundled many changes (M3 vs M4 wall −13.5 to −16.7% for 3,000 dispatches) so attribution is
  `[unverified]`. Probe if hot-path feedback is used per commit.

### 3.5 macOS 26 pitfalls

- Multiple concurrent `MTL4Compiler` instances corrupt the heap/crash on macOS 26.5 (Mesa KK_WORKAROUND_11 /
  FB22683138; fixed in macOS 27 beta 5) — **one compiler per device**. `[S]` METAL-WEB.md, Mesa docs.
- Metal 4 resources are untracked; explicit residency + barriers required; missing residency set gave silent
  no-op/zeros in our GPU-04 `[M]` and tmc. `[M]/[S]`
- Residency-set OOM on M4 Max 36 GB: MLX #3539 crashed in `AGXG16XFamilyResidencySet::_commitAddedAllocations`
  / `kIOGPUCommandBufferCallbackErrorOutOfMemory` at seq 1024 during LoRA backward (not graceful). Keep sets
  bounded, remove/end residency. `[S]`
- macOS 26 can kernel-panic (`IOGPUGroupMemory`) when resident Metal allocations exceed
  `recommendedMaxWorkingSetSize` (KK_WORKAROUND_20, fixed macOS 27) — cap ≤95% on 26. `[S]` MetalWatch UMA.
- `MTLResidencySet` teardown: llama.cpp #25937 `endResidency()` drops `currentAllocatedSize` immediately
  before wired RAM actually frees (waits until a GPU CB executes); drain ≥1 CB after remove/commit. `[S]`
  MetalWatch UMA.
- `MTL4CommandBuffer` holds unretained refs to resources, argument tables, PSOs, residency sets; manage
  lifetimes manually (Metal 4 removed retain semantics of Metal 3 CBs). `[S]` Apple GPT skill, MetalWatch.

### 3.6 Verdict

Metal 4 submission stack remains **the highest value × safety practical lever on M4 Max** for decode host
overhead and pipelining. The deeper rules are now known: per-thread argument tables, one allocator per open
CB, ring of 3, feedback for faults/allocator tickets, explicit residency, `Device` visibility default, no
fence pairs inside one encoder. The tempting `None`-visibility and no-barrier optimizations can give large
overlap wins (7× in independent-dispatch microbenchmarks) but must be validated bit-exact per kernel graph on
M4 Max before shipping in exact mode.

---

## 4. `bytesNoCopy`/mmap zero-copy weights, MTLIO prefetch rings, placement heap/KV paging (priority 4)

### 4.1 `bytesNoCopy`/mmap on unified memory

- **Contract:** `newBufferWithBytesNoCopy:length:options:deallocator:` requires page-aligned pointer and
  length ending on page boundary; `vm_page_size` = 16 KiB on Apple silicon. Memory not from `malloc`; wrap
  canonical VM slabs; buffer-backed `MTLTensor` shares storage with offset/stride constraints. `[S]` Apple
  docs, local headers, MetalWatch.
- **Measured:**
  - M4 Air: Metal kernel reading CPU-written `bytesNoCopy` memory **106.0 GB/s** vs GPU-warm **106.3 GB/s**
    (ratio 0.997); explicit `memcpy` same UMA **48.9 GB/s** (half-rate due read+write). `[S]` hiraditya.ai
    (2026-11-09), https://hiraditya.github.io/posts/apple-has-the-silicon-not-the-language/.
  - M4 Max 40c 64 GB (ZINC, Qwen3.5-35B-A3B-UD-Q4_K_XL): mmap→`bytesNoCopy` zero-copy loading; 20 GB loads
    "in the time it takes to parse GGUF metadata"; alignment offset tracking required (GGUF tensors not
    always page-aligned; wrong arithmetic = silent corruption). `[S]` zolotukhin.ai (2026-04-01).
  - M4 Max 128 GB (ds4, 2048 tokens, 43 layers, pure compute microbench): memcpy+per-layer sync 120.8 ms;
    memcpy+flush K=4 93.9 ms; zerocopy+sync 96.7 ms; **zerocopy+flush K=4 69.3 ms**. But on real 512-token
    prefill, cold `bytesNoCopy` pages serialized GPU page faults → **2.82 tok/s vs 17.5 tok/s CPU NEON (6×
    slower)**; pre-resident Metal phases reached **125 tok/s at 16k prefill (7.8× NEON)**. Wired limit default
    ~96 GiB on 128 GiB M4 Max; phase swap (release one set, register next) ~20–25 s each. `[S]`
    https://github.com/antirez/ds4/issues/172
  - llama.cpp Metal reads mmap'd file pages zero-copy via shared storage; replacing fault-streaming with
    explicit slice reads cut reads/token 1418→370 and cold-decode I/O 2.23×, +13–14% end-to-end (M5 Pro,
    Qwen3-Next-80B). `[S]` localvm-research state_of_the_art.md citing llama.cpp discussion #18758/#21223.
  - 16 KiB page is minimum paging unit; safetensors offsets are not page-aligned (root cause of MLX mmap
    dead-end), GGUF's are. `[S]` localvm-research.
- **Pitfalls:**
  - **mmap beyond EOF:** pages past file end SIGBUS on CPU and abort GPU command buffer
    (`Internal Error (IOAF code -536870211)`), and all subsequent GPU commands fail; `mmap` and
    `newBufferWithBytesNoCopy` both succeed silently. Check file size with `fstat`. `[S]` StackOverflow 74454489.
  - **Aliased VAs are not cache-coherent on AGX:** two distinct `MTLBuffer` VAs backed by same physical
    pages gave 60–64/64 stale reads even across `MTLBarrierScopeBuffers`, `MTLFence`, CB splits, vs 0/64 on
    one `MTLBuffer` (M4 Max hardware test); eliminates 33–60→20–25 ms BVH slow states on M4 Pro. Wrap each
    canonical slab once; pass offsets. `[S]` MetalWatch UMA guide.
  - **RO-wrapped pages drop GPU writes:** Metal snapshots protection at wrap time; GPU writes to RO-wrapped
    pages silently dropped. Keep canonical slabs RW. `[S]` MetalWatch UMA.
  - **Huge `bytesNoCopy` wires whole virtual length:** reading 1 MB of a 2 GB `bytesNoCopy` buffer still
    wired full 2.15 GB (M2 Pro test); Metal residency is whole-`MTLAllocation`, no sub-range residency. Use
    32–256 MiB slabs. `[S]` MetalWatch UMA.
  - **Misaligned pointer not reliably rejected:** 64 B past page returned a working buffer on M4/macOS
    27.0.1 (prior METAL-WEB); do not rely on nil return. `[S]/[unverified]`
  - **Purgeable/reclaim:** `MADV_FREE_REUSABLE` only debits unwired anonymous CPU pages; GPU wired pages
    need explicit residency remove + drain; `mlock` charges `vm.global_user_wire_limit` and can worsen
    compressor pressure; never wholesale-mlock anonymous slabs on 16–24 GB. `[S]` MetalWatch.
  - **Per-queue AGX scratch** scales with `maxTotalThreadsPerThreadgroup` (M2 16 GB: 32→920 MiB, 1024→2,259
    MiB per queue; 2 queues 4.5 GiB) — not M4-specific `[unverified]`, but keep one queue and tight
    `maxTotalThreadsPerThreadgroup`. `[S]` MetalWatch (M2).

### 4.2 MTLIOCommandQueue prefetch rings

- **API:** async file→GPU `loadBuffer:offset:size:sourceHandle:sourceHandleOffset:`, `makeIOHandle(url:)`,
  compressed `makeIOHandle(url:compressionMethod:)` (`.mtlio`), concurrent/serial queue, priorities,
  `maxCommandBufferCount`, `maxCommandsInFlight`, scratch allocator; synchronize via `MTLSharedEvent`.
  `[S]` `MTLIOCommandQueue.h`, WWDC22 10104.
- **Measured (prior METAL-WEB + our `[M]`):**
  - M4 Max tmc `fast-weight-loader` 64 MiB warm: batched 16 concurrent `loadBuffer` **23.67 GiB/s** vs
    mmap+copy 7.61, single loadBuffer 6.29, ReadFile+copy 4.16; exact CRC parity. `[S]` tmc.
  - Our `[M]` METAL-UNDOC.md: 128 MB (16×8 MB) POSIX Data+memcpy **8.15 GB/s** vs MTLIO concurrent 16
    batched **79.37 GB/s (9.74×)** (warm page cache, still copies into Metal buffers). `[M]`
  - Compression trades throughput for footprint: tmc `.mtlio` LZ4 1.16 GiB/s, LZFSE 0.55 GiB/s vs
    uncompressed 10.78 GiB/s; LZ4 ring 361.4→133.0 ms (2.72×), GPU idle gap 271.7→45.8 ms, 2-slot
    16 MiB placement heap for 128 MiB weights, bit-identical; LZFSE ring 1820.7→1373.9 ms (1.33×). `[S]` tmc.
  - MTLIO copies into Metal buffers (not zero-copy); it is the right path for cold-start weight load when
    the model fits in RAM, and for out-of-core only if I/O + decode overlap is worth the low compressed
    throughput. `[S]/[E]`

### 4.3 Placement heap / KV paging / placement sparse

- **Placement heap (M4 Max, tmc `heap-kv-allocator`):** 2,000 alloc/free of 256 KiB blocks in a 16 MiB
  placement heap: device `newBuffer` **27.59 µs/alloc** vs placement suballocation **2.06 µs/alloc (13.38×)**;
  exact heap-offset alignment, `makeAliasable` alias read/write, purgeable round-trip, residency set covers
  heap all verified. `[S]` tmc (METAL-WEB.md).
- **Rules:** heap hazard tracking defaults **untracked**; `makeAliasable` irreversible and applies to future
  suballocations; overlapping placement ranges implicitly aliased; `setPurgeableState`; placement heap can be
  committed in bulk to residency set. `[S]` `MTLHeap.h`, `MTLResource.h`.
- **Placement sparse (Metal 4 / Apple8+):** 16/64/256 KiB pages (`MTLSparsePageSize.size64`), map/unmap via
  `MTL4CommandQueue updateBufferMappings:heap:operations:count:` / `updateTextureMappings:...`, must barrier
  against `MTLStageResourceState`; heap `maxCompatiblePlacementSparsePageSize` ≥ resource page size; copy
  mappings walk tiles X/Y/Z; shared sparse tiles across two resources are not meaningful views. `[S]`
  `MTL4CommandQueue.h`, MetalWatch.
- **Measured sparse (game/texture workload, not LLM):** MetalWatch `nxnative` lazy 4 MiB sparse pools
  13,218→7,343 MB (−44.4%), churn 126.8→12.1 GB, worst spike 2,059→799 ms; Metal 4 `size64` serialized tile
  remaps 84.2%→0% flicker, 810× fewer 50–90 ms remaps. `[S]` MetalWatch UMA.
- **LLM/KV paging:** no M4 Max LLM measurement found for placement sparse KV paging or out-of-core KV
  oversubscription; high complexity, barrier/alias reasoning error-prone, no evidence of gain over
  placement heap + streaming. `[unverified]`
- **Pitfalls:** llama.cpp #25937 `endResidency()` drops `currentAllocatedSize` before wired RAM frees (needs
  a GPU CB to drain); MLX #3539 residency-set OOM on M4 Max 36 GB; 32 MiB lazy physical-heap chunking caused
  ~30–32.8 s GPU submit stalls on M3/M4/M5 Max (MetalWatch, not LLM-specific) — stage residency before
  publishing pages. `[S]` MetalWatch.

### 4.4 Verdict

- **Best safe weight-load path on M4 Max:** if weights fit in RAM, load once into shared/private buffers
  (batched MTLIO, 9.7× `[M]` / 23.7 GiB/s `[S]`), keep hot; zero-copy mmap saves the load copy only when
  pages are warm/prefaulted. Cold mmap pages can cost 6× on real prefill `[S]` ds4. If zero-copy, wrap
  canonical 32–256 MiB RW slabs once, round outward to 16 KiB pages, pass offsets, and never alias VAs.
- **Placement heap** is useful for KV/scratch suballocation overhead (13× `[S]`) and memory reuse; **placement
  sparse** is a high-complexity oversubscription tool with no M4 LLM evidence — park.

---

## 5. bf16 numerics, specialization codegen, G16 disassembly (priority 5)

### 5.1 bf16 numerics on M4 MPP / simdgroup

- **Type/semantics (MSL 4.1):** keyword `bfloat`; implicit conversion only to greater-rank float (`float`),
  not half; `static_cast` float→bfloat rounds ties-to-even; §8.6 says float→bfloat rounds mantissa RTNE,
  bfloat→float lossless; Table 8.4 bfloat `+ - * /` correctly rounded; §8.1 denormals may flush to zero;
  fast math makes NaN/INF behavior undefined; MSL 4.1 adds `-fmetal-rtz-fp-conversion` (float-to-float
  conversions RTZ for non-Metal API compatibility). `[S]` MSL 4.1 spec.
- **Speed on M4 (our `[M]`, METAL-UNDOC.md):** simdgroup bfloat8x8→float 12.95 TFLOPS vs half 15.61 (−17%)
  `[M]`; MPP `matmul2d` bfloat×bfloat→float 15.16 TFLOPS vs fp16 15.24 at 4096³ (2048³ 10.92 vs 10.04;
  1024³ 8.03 vs 8.04) `[M]`. Native bf16 available, no throughput win over fp16 at large shapes.
- **Accumulation:** Rigel hostile K=128 cell (one 448 + 127×0.0625 = 455.9375 exact) returned bit-exact for
  fp8 `matmul2d`, proving accumulator ≥fp32; applies to the MPP path generally, not bf16-specific. `[S]`
  Rigel. M4 Pro Helion int8 accumulator >2^24 is the opposite kind of surprise for integer paths `[S]`
  Helion #4921. No direct M4 MPP bf16-vs-float64 error sweep found `[unverified]`.
- **Accuracy expectations:** bf16 has 8-bit mantissa (vs fp16 10-bit) but fp32 exponent; for dot products the
  accumulator is fp32, so error is dominated by input quantization/rounding and output rounding. PyTorch MPS
  gist M4 Max tolerances: fp16 1e-2, bf16 5e-2; fp16/bf16 errors "dominated by rounding the output". `[S]`
  gist. For our exact mode, bf16 weights/activations are L4 (lossy) unless a specific cspec fixes rounding
  order and reference is bf16-rounded; do not assume bf16 is exact for fp32 inputs.
- **Compiler bf16 miscompiles (critical for exact/correctness):**
  - Helion #4878 (M5 Max, macOS 27): in fragment kernels Metal compiles some float→bfloat conversions as
    conversions to half; the bfloat holds the value's half bits (1.0 reads back as 2^-7). 8 of 120 causal
    GQA attention fragment configs on 8×8 atom (max error 112–502) and 23 on 16×16 atom wrong. Workaround:
    explicit integer RTNE `helion_bf16_cast`. `[S]` https://github.com/pytorch/helion/pull/4878
  - Helion #4714: Metal turns float→bfloat conversion of a float arg bound by value or a 0-dim tensor load
    into 0 when kernel also reads it as float; `torch.where(x>0,x,s)` beside `x*s` gave 2080/4096 wrong
    elements. Also notes Metal's cast flushes bf16 subnormals while integer RTNE keeps them. `[S]`
    https://github.com/pytorch/helion/pull/4714
  - llama.cpp commit 87f816e: Tensor API rounds float operands to reduced precision; F32 src1 matmuls are
    moved off the tensor API to the simdgroup path. BF16 src1 with `LLAMA_MOE_AMAX_SKIP=1` gave pp512 +2.1%,
    tg128 +22.2% on M5 Max; M2 Ultra legacy BF16 path tg128 +25.5%. `[S]` llama.cpp commit 87f816e.
  - metaltile codegen note: `__bf16_to_f32` builtin slow on M2 (gen-8 lacks M3+ tensor unit); raw upper-16-bit
    reinterpret truncates (not RTNE), ≤1 ULP per cast, fails tight tolerance on many small post-normalized
    values. `[S]` docs.rs metaltile-codegen `MslConfig`.
- **Recommendation:** in exact mode, convert float→bfloat with an explicit RTNE integer bit routine
  (`bits += ((bits>>16)&1) + 0x7FFF; bits >>= 16`, NaN preserve), never rely on implicit casts in
  fragment/MPP kernels; compare against CPU bf16 twin. For FAST mode, native bf16 MPP/simdgroup is viable at
  ~fp16 speed; measure KL/perplexity cost (L4).

### 5.2 Function constants, static extents, `requiredThreadsPerThreadgroup` codegen

- **Static extents:** Apple MPP guide §2.3.5: implementation bounds-checks all loads when tensor extents are
  smaller than the descriptor tile; use static tensor extents for full aligned tiles to eliminate bounds
  checks, `dynamic_extent` on partial axes; alignment function constants choose full vs partial tile paths;
  kernel implementations use static extents for full tiles and dynamic for partial. Apple docs inline ML ops:
  "Static extents let the operation skip edge handling, which improves runtime performance." `[S]`
- **Trap:** static slice is treated as in-bounds; scratchy M5 small-M tests passed then real shape
  page-faulted reading/writing past row M. Use `dynamic_extent` on any edge that can be partial. `[S]`
  scratchy #118.
- **Function constants:** program-scope `constant bool x [[function_constant(i)]]`; bound at pipeline creation
  via `MTLFunctionConstantValues` / `MTL4SpecializedFunctionDescriptor`; backend folds branches and deletes
  dead code, changing register allocation; each new combination is a backend compile unless cached (system
  cache/archive); a constant bound to an undeclared index is silently ignored. MLX `steel_gemm_fused.h` uses
  `align_M/N/K` (200–202), `has_batch` (10), `use_out_source` (100), `do_axpby` (110); llama.cpp
  `FC_flash_attn_ext_*` uses mask/block-size constants and passes stride ints as constants. `max_total_threads_per_threadgroup`
  is a separate promise to the register allocator. `[S]` metalworking ch.8, MLX `matmul.cpp`, MSL 4.1 §5.8.
- **`requiredThreadsPerThreadgroup`:** MSL `[[required_threads_per_threadgroup]]` (Metal 4); pipeline
  descriptor property; if both function attribute and device property set they must match or PSO creation
  fails. Tungsten M5 Max: cooperative-tensor kernels built via legacy `newComputePipelineStateWithFunction:`
  silently mis-dispatch; MTL4 compiler + `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup = 128`
  fixed multi-tile correctness. `[S]` Tungsten, MSL spec §5.1.3.
- **Measured M4 codegen gains:** none found for function constants/static extents/required threads on M4 Max;
  lastowl's `HAS_BIAS` function constant measured **no throughput change** (9.66 vs ~9.5 TF) but kept exact
  register footprint/occupancy on an occupancy-bound kernel (M5 Pro). `[S]` lastowl. `[unverified]` for M4
  magnitude; likely small unless partial tiles dominate or branch registers reduce occupancy.

### 5.3 G16 ISA / disassembly tools and techniques

| Tool | What it does / M4 status |
|---|---|
| **`xLPMG/agx-disassembler`** (`agx-disasm`) | Pure-Python AGX3 disassembler for Apple9 slices (`applegpu_g15g/g15s/g15d/g16g/g16s`); **M4 Max `g16s` verified on hardware**, including MPP kernels. Reads `.archive` (MTLBinaryArchive) and `.metallib`; `info` (registers, threadgroup memory, spill bytes, bindings), `disasm --summary/--cfg/--loops/--dataflow/--stalls/--counts/--dot/--svg/--json`. Static CFG/stall heuristic, not a decompiler; no AIR-only disassembly; Apple10 (M5) unsupported. `[S]` https://github.com/xLPMG/agx-disassembler |
| **`xcrun metal-objdump` / `air-objdump` / `air-nm`** | Apple toolchain; `metal-objdump -d file.metallib` dumps AIR/LLVM IR and metadata; `air-objdump` decodes reflection/`air.*` metadata; `air-nm` lists symbols. Used by Liam Drew, Metal.jl, Modular issue #7181, MetallibSupportPkg. `[S]` |
| **`xcrun metal-tt`** | Offline Metal translator: `.metallib` + `.mtlp-json` descriptor → GPU binary slice for `-arch applegpu_g16s` (M4 Max) etc.; also builds archives from pipeline scripts (WWDC25 254). Needed to produce offline G16 slices for disassembly or cross-compile. `[S]` dougallj/applegpu, WWDC25 254. |
| **`computer-graphics-tools/metal-perf`** | Wraps Xcode 27 `gpucapture`/`gpudebug`, `metal-tt`, `metal-objdump`; static AGX3 register/occupancy cliff/code-size analysis (<100 ms), extracts debug GPU Mach-O slices from Metal shader cache, source-line attribution, AIR call trees, thermal/power gating. Requires Xcode 27 for capture/profile/shaders/counters; shader/air work with Metal toolchain. `[S]` https://github.com/computer-graphics-tools/metal-perf |
| **`dougallj/applegpu`** | G13 (M1) disassembler/emulator/assembler, `compiler_explorer.py`; can consume `metal-tt` gpubin for other chips, but **G16 decoding is not supported** (Aras Pranckevičius/TellowKrinkle Mastodon Oct 2026). Prior art for AGX3 naming. `[S]` https://github.com/dougallj/applegpu |
| **`go-macos/metallib`** | Pure-Go reader for Metal binary archives + disassembler; G13 tables from Mesa AGX2; G15 subset planned; **G16 "research: no public ISA description"**. `[S]` https://github.com/go-macos/metallib |
| **`Metal.jl` `metallib`** | Container tool: `info`, `dump`, `reflect` (decode reflection or runtime), `dis` (AIR module as bitcode/text LLVM IR), `as` (package IR), `load --pipeline`, `validate`; documents metallib format versions (macOS 26 → AIR 2.8/MSL 4.0; macOS 27 → AIR 2.9/MSL 4.1). `[S]` https://metal.juliagpu.org/stable/developers/hacking/ |

- **Techniques:** (1) compile kernel to `.metallib` or binary archive; (2) `xcrun metal-objdump -d` for AIR
  to inspect math flags, `llvm.fmuladd`, MPP lowering, `air.*` calls; (3) `agx-disasm info` for
  registers/threadgroup/spills; `disasm --cfg --loops --stalls --counts` for AGX3 machine code on G16; (4)
  `metal-tt -arch applegpu_g16s` to generate the M4 Max slice offline if runtime cache is inconvenient; (5)
  `metal-perf extract/lines/inlines/air` for shader-cache debug binaries and source attribution (Xcode 27
  tooling); (6) don't ship dependencies on reverse-engineered tools; treat them as debugging instruments.
  `[S]` metalworking ch.26, agx-disassembler, metal-perf, Metal.jl.

### 5.4 Verdict

Native bf16 is available and roughly fp16-speed on M4 MPP (`[M]` 15.16 vs 15.24 TFLOP/s), with ≥fp32
accumulation on the MPP path `[S]` Rigel; the real risk is implicit-cast miscompiles (Helion #4878/#4714), so
exact-mode should use explicit integer RTNE casts and validate against the CPU twin. Function constants/static
extents are worthwhile hygiene for aligned shapes but have no demonstrated M4 speedup in our sources; avoid
static slices on partial edges. G16 disassembly is available via `agx-disasm` (M4 Max verified) plus
`metal-objdump`/`metal-tt`/`metal-perf` for AIR and code-size/occupancy inspection.

---

## 6. Newly discovered / 2026 features (priority 6)

### 6.1 Metal 4.1 / macOS 27 (NOT available on our macOS 26.5.2 / Xcode 26.6)

- **Toolchain/OS gate:** Xcode 26.5 and 26.6 RC still emit MSL 4.0; only Xcode 27 emits `__METAL_VERSION__
  410`; a 4.1 library refuses to load on macOS 26.5 ("language version 4.1 is not supported on this OS").
  `MTLLanguageVersion4_1` is `API_AVAILABLE(macos(27.0))`. `[S]` Rigel, scratchy #118.
- **New data types/formats (MSL 4.1 / macOS 27):** `metal_fp8_e4m3_format`, `metal_fp8_e5m2_format`,
  `metal_fp4_e2m1_format`, `int2b_format`, `uint2b_format`, `metal_fp8_ue8m0_format` (scale plane). `[S]` MSL
  4.1 Table 2.14, WWDC26 330.
- **Multi-plane `MTLTensor` + E8M0 scale plane:** `MTLTensorAuxiliaryPlaneDescriptor` +
  `MTLTensorAuxiliaryPlaneDescriptorMap` + `MTLTensorPlaneTypeScales`; `blockFactors` (e.g. 32×1 = one scale
  per 32 data elements); MSL `tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>`;
  slice data+scale together. Compiled contract: scale type must be `metal_fp8_ue8m0_format`, block0==32,
  block1==1, scaled right operand requires `transpose_right==true`, left `transpose_left==false`. Arbitrary
  fp16 block-32 scales (e.g. LLaDA) are rejected. `[S]` WWDC26 330, john-rocky header asserts.
- **Measured M4 Max / M5 / M6 behavior:** Rigel M4 Max fp8 E4M3 0.87/0.93/0.94× fp16 at 512/1024/2048
  (emulated on shader cores; E4M3 saturates ±448, E5M2 overflows to ±inf, representable sets OCP-exact).
  `[S]` Rigel. scratchy base M5: fp8×fp8 16.4 TF (same as f16), fp4 12.9–13.5 (0.8×), MXFP8×MXFP8 11.2–12.2
  (0.7×); Precisit M6 plain FP8 2.08–2.17× fp16 (M6 only), MXFP8 1.13×, FP4 ~1.08×. `[S]` Precisit. On M4,
  Metal 4.1 low-precision formats are a footprint/dynamic-range feature, not throughput. `[S]`
- **In-shader `pack`/`unpack` (4.1):** fp8→half 1.85× faster than software decode; u4→half no faster;
  fp4→half 4.6× slower than lookup table. Trap: `packed_metal_fp8_e4m3<4>(uint)` silently broadcasts low byte
  (takes `packed_vec<uchar,4>`); use `as_type<uchar4>(word)`. `[S]` scratchy #118.
- **Relaxed `threadgroup_barrier` with explicit memory order (4.1):** `memory_order_relaxed` 1.76× cheaper
  but no memory ordering; acq_rel = seq_cst cost. `[S]` scratchy #118, MSL 4.1 §6.16.
- **Persistent kernels / forward progress (4.1):** `[[persistent]]`,
  `[[forward_progress_usage(simdgroup_parallel)]]`, `atomic_wait`/`notify`, `critical_section`,
  `contentionRelief`; on base M5 (family 10) `recommendedPersistentThreadgroupsPerGrid` returns 0 in all 12
  combos and `atomic_wait_explicit_simdgroup` fails PSO creation ("SIMDGroupParallelForwardProgress feature
  is used in an unsupported shader stage and/or device"); untested on M4 (Apple9) and family 11 (M5 Pro/Max/
  Ultra). `contentionRelief` accepted, no measurable effect (16M atomics 0.664 vs 0.658 ms). `[S]` scratchy #118.
- **New tools (macOS 27):** `gpucapture` / `gpudebug` command-line frame capture/analysis (WWDC26 357),
  `metalperftrace` collect/overview with `--last` / `--json`, StateReporting API for domains/states/metadata,
  MetricKit Metal frame-rate metrics (WWDC26 388), MetalFX neural upscaling/denoising using Neural Engine +
  Neural Accelerators on M5 Pro/Max (WWDC26 Metal guide, 359). Not available on macOS 26.5.2. `[S]`
- **WWDC26 330 quantized TensorOps + FlashAttention recipe:** quantized tensors direct into `matmul2d`; custom
  format dequant into cooperative tensor; `execution_simdgroup` scope; `reduce_rows` + `map_iterator` for
  in-register softmax; second matmul takes cooperative left input with `is_compatible_as_left_input` guard and
  threadgroup fallback. `[S]` https://developer.apple.com/videos/play/wwdc2026/330/

### 6.2 Undocumented / poorly documented compiler & ISA findings

- **`simdgroup_async_copy` on M4 via hand-written AIR (May 2026):** frontend now rejects asm labels starting
  `air.` (even escaped); new `air.async_wg_copy`/`air.async_wg_strided_copy`/`air.wait_wg_events` exist in
  `air-nt` but are **not lowered** in `libapplegpu-nt.dylib` on M4 (PSO creation fails: "unlowered function
  call to air.async_wg_copy..."). Old `air.simdgroup_async_copy_1d/2d.read/write(.unchecked)` and
  `air.wait_simdgroup_events` still lower in backend; must build IR by hand (`metal -emit-llvm -S` → edit →
  `metal-as` → `metallib`). Wrong argument shape (4-arg wg shape instead of 12-arg 2D) silently lowers to a
  no-op. M4 benchmark: 256 B copy 70 GB/s, 2 KB 951 GB/s, soft cap ~950 GB/s, 4.7 µs minimum round-trip;
  manual cooperative `float4` load peaks 1454 GB/s at 16 KB (>50% faster); beyond 16 KB in flight throughput
  drops due 32 KB threadgroup limit/occupancy; 8 simdgroups ~6× faster than 1 on M4 (opposite of M2 report).
  Only plausible use is overlapping next-tile load with matmul; undocumented/fragile, not for production. `[S]`
  https://ighoshsubho.bearblog.dev/reverse-engineering-apples-simdgroup-async-copy-on-m4/
- **Recovered M4 cooperative fragment layout:** Rigel pure layout query (no GEMM): single SIMD-group per-lane
  capacity `2(M/8)(N/8)`; repeating 8×8 base fragment, lane owns two vertically adjacent rows of one column
  of its quadrant; input A/B share identical 8×8 swizzle (unified partition across operands/output). `[S]`
  Rigel.
- **MPP int8/int4 accumulator on M4:** accumulates through float; rounds int32 accumulator past 2^24 on M4
  Pro (Helion KNOWN_GAPS). `[S]` Helion #4921.
- **`MTL4CommitFeedback`/error enum collision:** no PageFault case; page fault surfaces as Internal=6. `[S]`
  MetalWatch.
- **`MTLBinaryArchive` >2 GiB serialization crash** (32-bit offset wrap in `MTLMetalScriptBuilderImpl::
  initFromData`, crash reports 3.1 GB + 2.3 GB Malloc Large; no size query/eviction); bound archive (e.g.
  256 MiB) or split. `[S]` Provenance-Emu/iCube #249.
- **Archive `MDB_MAP_FULL` consolidation loss:** oversized consolidation serializer returns `MDB_MAP_FULL:
  Environment mapsize limit reached`; new pipelines in that period not persisted; retry repeats; split inputs
  / flush periodically. `[S]` nxnative #1805 (Epic report same error on older API).
- **Metal maps whole archive into RAM on open:** 395 files burned 1.9 GB RAM and 2.7 s launch; mutable
  archives double RAM; index pipeline→file and cap open archives (16 LRU). `[S]` MetalWatch citing mullion
  #623.
- **macOS 26 IOGPUGroupMemory panic above `recommendedMaxWorkingSetSize`** (fixed 27); cap ≤95% on 26. `[S]`
  MetalWatch.
- **llama.cpp/MLX/harness drift:** `languageVersion` defaults from deployment target (Metal 3.2 on minos 14 →
  no `mpp`); MLX #3586 local Xcode 26.5 build miscompiled NAX GEMM (PyPI SDK 26.4 artifact fine); Mojo
  issue #7181 `MACOSX_DEPLOYMENT_TARGET=14.0` produced empty metallib and poisoned cache. Set
  `languageVersion=.version4_0` and explicit deployment target; clear caches when toolchain changes. `[S]`
  METAL-WEB.md, Modular #7181.

### 6.3 Other 2026 papers/reports worth watching

- **BaseRT (arXiv 2607.00501, Jul 2026):** native Metal runtime claiming up to 1.56× decode over llama.cpp
  and 1.35× over MLX on M3/M4 Pro (Qwen3, Llama 3.2, Gemma 4 Q4/Q8), large MoE prefill margins; source
  https://github.com/basecompute/baseRT. Follow-up on M5 NA (arXiv 2607.19438). `[S]` (abstract only;
  M4 Pro, not M4 Max; not independently reproduced).
- **vllm-mlx (arXiv 2601.19139, Jan 2026):** M4 Max 128 GB, MLX-native continuous batching to 4.3× at 16
  concurrent requests; 525 tok/s text; prefix caching 28× repeated image queries. `[S]`
- **Integer-Exact Microscaling MXFP4 on INT8 matrix units (arXiv 2611.00486, Oct 2026):** notes macOS 26.6
  headers accept half/bfloat/float/int8/uint8 + packed 4-bit int, no FP8/FP4 (macOS 27 adds them; not
  measured there); Apple publishes no per-type throughput. `[S]`
- **Forge M5 Max probe (Jul 2026):** MPP matmul2d 64×32×4 SG f32 accumulate: 2048³ MPP f16 51.6 TFLOP/s vs
  simdgroup f16 10.6 T (4.9×); M5 has real accelerator hardware; M4 does not (Rigel). `[S]`
  https://git.spboucher.ai/forge/blob/main/RESEARCH.md
- **Amanita LoRA Metal GEMM (M1 Pro, Jul 2026):** `simdgroup_matrix` accumulator type matters hugely: half×half→float
  3296 GF/s vs half×half→half 122 GF/s (27×); bfloat→float 83 GF/s on M1 Pro (emulated there; M4 has native
  `simdgroup_bfloat8x8` `[M]` 12.95 TF). Use fp32 accumulators. `[S]`
  https://amanitaproject.com/posts/2026-07-29-metal-gemm-kernels-for-lora-training/

---

## 7. `MTL4CounterHeap` vs legacy timing; `MTL4PipelineDataSetSerializer`/`MTL4Archive` runtime (priority 7)

### 7.1 `MTL4CounterHeap`

- **API details (local `MTL4Counters.h`, `MTL4CommandBuffer.h`, `MTL4CommandEncoder.h`):** opaque
  driver-controlled heap of `MTL4TimestampHeapEntry { uint64_t timestamp }`; `Relaxed` (lowest overhead, may
  sample at encoder boundaries) vs `Precise` (most detail, may split encoders/performance penalty). Write via
  compute encoder `writeTimestampWithGranularity:intoHeap:atIndex:`, render encoder afterStage, or
  command-buffer-level `writeTimestampIntoHeap:atIndex:` (captures after prior work; later work may already
  start). CPU `resolveCounterRange:` returns tightly packed NSData; app must ensure GPU work completed (a
  `MTLSharedEvent` signaled after writers + CPU wait is sufficient). GPU resolve
  `resolveCounterHeap:withRange:intoBuffer:waitFence:updateFence:` runs in **MTLStageBlit** — barrier against
  it before reading. `invalidateCounterRange:` immediate on CPU, heap must not be in GPU use; invalidated
  entries read 0. Calibration via `MTLDevice sampleTimestamps:gpuTimestamp:` to map GPU ticks to CPU ns;
  `QueryTimestampFrequency` for Metal 4; tmc probe reported freq 24,000,000 Hz on M4 Max `[S]`. `[S]` local
  headers, tmc metalcounters docs.
- **Measured cost/accuracy (M4 Max, tmc `dispatch-profiler`, 32-dispatch synthetic transformer micro-layer):**
  - Metal 3 `MTLCounterSampleBuffer`: barrier-serialized 64 samples 498.29 µs vs unsampled 379.25 µs →
    **+1.861 µs/sample**; single serial pass 378.88 µs; single concurrent pass 74.79 µs (5.07× overlap).
  - Metal 4 `MTL4CounterHeap`: barrier-serialized 33 precise samples 520.29 µs vs 2-sample start/end
    392.54 µs → **+4.121 µs/sample** (31 extra samples); concurrent no barriers 74.38 µs (7.00× overlap);
    per-stage medians 12.17–20.21 µs (Metal 3 12.00–18.62). `[S]` tmc dispatch-profiler README/pkg.go.dev.
  - Metal 3 sample buffer on macOS 26 (M3 Pro/M4 Max, wgpu #9414): timestamps return zeros, or GPU resolve
    committed before sampling completion valid 4/100 vs 100/100 when encoded/committed after completion;
    GPU clock itself works. `[S]` METAL-WEB.md.
- **Verdict:** use `MTL4CounterHeap` on macOS 26, `Relaxed` for low-overhead spans, `Precise` only in probes;
  per-dispatch precise sampling perturbs the workload by ~4 µs/sample (compare to dispatch cost 1.66–3.5 µs
  `[S]` scratchy), so measure unsampled wall/event timing for real decisions and use timestamps only for
  attribution. Do not compare spans taken with different granularity.

### 7.2 `MTL4CommitFeedback` timing

Covered in §3.4: coarse host-time `GPUStartTime`/`GPUEndTime`, callback on feedback queue, good for async
fault latch and allocator reuse tickets; not per-dispatch; no PageFault error code; overhead `[unverified]`.
Use `MTL4CounterHeap` for per-kernel timing.

### 7.3 `MTL4PipelineDataSetSerializer` / `MTL4Archive` runtime details

- **Flow (Apple docs, WWDC25 254, GPT skill):** create `MTL4PipelineDataSetSerializerDescriptor` with
  `CaptureDescriptors` (pipeline script `.mtl4-json` for `metal-tt` offline build) and/or `CaptureBinaries`
  (binary archive); attach to `MTL4CompilerDescriptor.pipelineDataSetSerializer`; compile pipelines with
  `MTL4Compiler`; `serializeAsArchiveAndFlushToURL:error:`; later `device newArchiveWithURL:` and pass
  archive in `MTL4CompilerTaskOptions.lookupArchives` (searched in array order; only compatible-device
  archives; miss falls back to compile). `MTL4Archive` is read-only `Sendable`, can hold IR/GPU/system
  binaries or combination. Binary archives are compatible across Metal 3 and Metal 4. System-wide shader
  cache also exists; descriptor array order affects cache key (keep order stable). `[S]` local headers, Apple
  docs, GPT `creating-metal4-shader-pipelines`.
- **Measured cold-start (M4 Max):**
  - tmc `pipeline-cache-bench` (16 kernels, fresh subprocess, source nonce bypasses system cache): cold total
    507.1 ms (incl. serialize 64.4 ms) → warm 102.9 ms; 16× archive load **2.39 ms (184.6×)**, archive
    223.6 KiB, 16/16 bit-identical; legacy `MTLBinaryArchive` cold total 1687 ms → warm 107.2 ms; pipeline
    creation 1.377 s→9.11 ms (151×). MSL mutation invalidated old archive under strict lookup. `[S]` tmc.
  - Our `[M]` METAL-UNDOC.md `METAL-archive-heavy.txt`: 16 heavy kernels (400 fma statements) fresh names:
    cold compile 134.67 ms total; archive create 148.60 ms + serialize 160.89 ms, size **541,616 B**; fresh
    process archive load **0.26 ms** + 16 pipelines **0.57 ms** = **0.83 ms** total → **~162× faster
    pipeline creation**. Trivial 64 tiny kernels cold 1.99 ms vs archived 1.79 ms (~1.1× only). `[M]`
- **Runtime failures/pitfalls:**
  - **Concurrent capture into one serializer crashes (FB25478288, still on macOS 27.2/Xcode 27.2):**
    use-after-free in `MultiLevelAirntBinaryCache::getElementAtDestination` when compiles share a stage
    function; second crash null-deref in `dispatch_data_create_map` when `serializeAsArchiveAndFlushToURL:`
    runs while other threads compile. Workaround: lock per stage function / serialize capture and wait for
    in-flight tasks before flushing; repro `Aeonitis/metal4-capture-race`. `[S]` Apple forum/MacGameFix #393,
    METAL-WEB.md.
  - **Multiple `MTL4Compiler` instances concurrently** corrupt heap/crash on macOS 26.5 (Mesa
    KK_WORKAROUND_11/FB22683138; fixed 27 beta 5) — share one compiler per device. `[S]` METAL-WEB.md.
  - **Legacy archive >2 GiB serialization wrap crash** (iCube #249) and **MDB_MAP_FULL** on oversized
    consolidation (nxnative #1805): bound archive size, split/periodic flush; failure leaves old archive but
    loses new captures; `MDB_MAP_FULL` may recur every launch. `[S]`
  - **Archive memory map on open:** whole archive mapped into process RAM (395 files = 1.9 GB, 2.7 s; mutable
    archives double RAM); cap open archives (16 LRU / 4 under pressure) and index pipeline→file. `[S]`
    MetalWatch (mullion #623).
  - **Lookup miss is normal:** no matching pipeline, incompatible OS, incompatible GPU architecture; must
    handle nil/throw and fall back to compile. Don't use `failOnBinaryArchiveMiss` in production (only to
    test coverage). `[S]` WWDC25 254, Irurueta docs.
  - **Archive is GPU/OS-specific:** ship per architecture/OS or build on first launch in background; version
    file name and rebuild on mismatch. `[S]` Irurueta docs.

### 7.4 Verdict

CounterHeap is the correct timing backend on macOS 26; budget ~4 µs per precise sample and use relaxed/unsampled
for real timing. Archive/serializer cold-start is high-value and low-risk with a compile fallback; keep
capture single-threaded/serialized, flush after tasks complete, bound archive size, cap open archives, and
never assume a lookup hit.

---

## 8. Ranked top candidates (value × safety; 1–5 each)

Scores are `[E]` for M4 Max LLM inference. Value = expected effect on our inference path (decode host latency,
prefill, cold start, correctness); safety = likelihood of no correctness/regression/operational risk with the
stated guardrails. Probe recipes are in §9.

| Rank | Candidate | Value | Safety | Score | Expected M4 Max inference value | Key evidence |
|---:|---|---:|---:|---:|---|---|
| 1 | **Metal 4 submission stack hardening + visibility/barrier ablation** (arg-table reuse/mutation, per-thread tables, allocator ring, `Device` vs `None` vs `ResourceAlias`, no-barrier independent overlap, feedback fault latch) | 5 | 4 | **20** | Decode host latency 1.5–2× sync step `[M]/[S]`; overlap of independent heads 5–7× `[S]`; pipelined floor ~72 µs GPU-bound; tail p99 1.7× better `[S]` | tmc metal4-ml-compute/dispatch-profiler, scratchy #118/8822b93, Apple GPT skills, our `[M]` |
| 2 | **Batched `MTLIOCommandQueue` weight load + zero-copy mmap only with warm/prefaulted pages** (canonical 16 KiB-aligned RW slabs, offsets; avoid cold `bytesNoCopy` faults; never alias VAs) | 4 | 5 | **20** | Cold-start weight load 9.7× `[M]` / 23.7 GiB/s `[S]` vs POSIX; zero-copy avoids copy when warm (106 GB/s `[S]`); cold mmap can be 6× slower `[S]` | tmc fast-weight-loader/async-prefetch-ring, zolotukhin, hiraditya, antirez/ds4 #172, MetalWatch, StackOverflow |
| 3 | **bf16 exactness hygiene + native bf16 MPP/simdgroup** (explicit integer RTNE casts, ≥fp32 accumulator verification, no implicit casts in fragment/MPP kernels) | 4 | 4 | **16** | Native bf16 ~fp16 speed `[M]` (15.16 vs 15.24 TF at 4096³); avoids compiler miscompiles (1.0→2^-7, scalar→0) `[S]`; correctness gate for bf16 artifacts | METAL-UNDOC.md, MSL 4.1, Helion #4878/#4714, Rigel, llama.cpp 87f816e |
| 4 | **Function constants + static extents + `requiredThreadsPerThreadgroup`/MTL4Compiler path** (aligned vs ragged pipelines; never static-slice partial edges; cooperative kernels via MTL4 compiler) | 4 | 4 | **16** | Removes bounds checks/edge code on aligned tiles; fixes silent mis-dispatch of cooperative kernels `[S]`; magnitude on M4 unmeasured `[unverified]` | Apple MPP guide, MSL 4.1, metalworking ch.8, Tungsten, scratchy #118 trap |
| 5 | **`MTL4Archive`/serializer cold-start + archive runtime hygiene** (bounded single-thread capture, flush after tasks, lookup fallback, archive RAM cap) | 3 | 4 | **12** | Pipeline creation ~150–185× `[S]` / ~162× `[M]`; total fresh-process cold start from ~0.5–1.7 s to ~0.10 s `[S]`; trivial kernels only ~1.1× `[M]` | tmc pipeline-cache-bench, our `[M]`, FB25478288, iCube #249, nxnative #1805, MetalWatch |
| 6 | **MPP `cooperative_tensor` epilogue fusion / in-register dequant** (only where MPP already used; probe layout + compatibility; minimize MPP barriers; keep cooperative tiles small) | 4 | 3 | **12** | +6.5–12.9% in-cache GEMM epilogue `[S]` Rigel; barrier/register reductions 219.4→214.8 µs, 233→227 µs `[S]` Helion; attention negative 3.6–9× `[S]`; no M4 accelerator | Rigel, Helion #4921/#4922/#4885, llama.cpp #20962 (M5), lastowl, MLX NAX |
| 7 | **`MTL4CounterHeap` timing + `MTL4CommitFeedback` fault/allocator tickets** (relaxed spans, precise only in probes, unsampled baselines, calibrate ticks) | 3 | 4 | **12** | Measurement enabler; avoids legacy zero/race `[S]`; precise sample costs +4.121 µs/sample `[S]`; feedback fault enum collision | tmc dispatch-profiler, wgpu #9414, local headers, MetalWatch |
| 8 | **Placement heap for KV/scratch suballocation** (preallocated heap, alias/purgeable only with lifecycle proof, drain residency on teardown) | 3 | 3 | **9** | 13.4× lower alloc/free cost `[S]` tmc (2.06 vs 27.59 µs/alloc); useful only if per-token dynamic allocation exists; our runtime can preallocate | tmc heap-kv-allocator, `MTLHeap.h`, MetalWatch, llama.cpp #25937, MLX #3539 |
| 9 | **MPP `int4b_format`/`uint4b_format` + host MTLTensor packing** (uniform int4 right operand; N%128, K%32; manual scales; correctness gate for >2^24 accumulator) | 3 | 2 | **6** | Memory footprint / dequant-avoidance; M4 throughput ≈ fp16 `[S]/[E]`; M4 int8 accumulator precision hazard `[S]`; packing traps | local headers, Helion #4901/#4921, john-rocky, Precisit, scratchy #118, lastowl |
| 10 | **G16 ISA/disassembly + static codegen inspection** (`agx-disasm`, `metal-objdump`, `metal-tt`, `metal-perf`) | 2 | 5 | **10** | Enabler: register/spill/occupancy/instruction attribution for tuning; no direct runtime speed | agx-disassembler, metal-perf, Metal.jl, metalworking ch.26 |
| 11 | **Undocumented `simdgroup_async_copy` via hand-written AIR** (M4 backend still lowers; frontend blocks asm labels; new wg copy unlowered) | 3 | 1 | **3** | Only copy/compute overlap potential; raw async throughput below manual loads (950 vs 1454 GB/s `[S]`), silent no-op trap, unsupported/fragile | Subho M4 article, prior METAL-WEB async caution |
| 12 | **Placement sparse >RAM paging / out-of-core KV** (Metal 4 Apple8+, `MTLStageResourceState` barriers, ResourceAlias) | 2 | 1 | **2** | No M4 LLM measurement; high complexity/alias hazards; only if model > RAM | MetalWatch, Apple headers, prior METAL-WEB |
| 13 | **Metal 4.1 fp8/fp4/int2/scale planes / persistent kernels** | 1 | 2 | **2** | Not available on macOS 26.5.2/Xcode 26.6; M4 fp8 emulated 0.87–0.94× fp16 `[S]`; revisit on macOS 27 (scale-plane E8M0 only, right operand transposed) | Rigel, scratchy #118, Precisit, WWDC26 330, john-rocky |

**Bottom line for our M4 Max path:** prioritise (1) Metal 4 host submission + careful visibility/overlap
validation, (2) safe weight loading (batched MTLIO / warm zero-copy), (3) bf16 cast correctness + native bf16
where L4 allows, (4) codegen specialization (`requiredThreadsPerThreadgroup`, static extents with safe edges).
Treat MPP cooperative fusion as a targeted custom-kernel optimization, not a platform win on M4; treat int4b
MPP as experimental until the M4 accumulator precision and packing rules are verified by probe; avoid
placement sparse and undocumented async copy for production.

---

## 9. Concrete probe recipes (no execution done here; run via `probes/harness/ixprobe`)

All recipes: build with `taskpolicy -b nice -n 19 ... -j 2`; run one GPU job at a time under
`probes/harness/ixprobe` lease; tiny valid buffers (≤ a few hundred MiB), seconds of active work; interleave
baseline/variant in the same process; correctness gate (bitwise/ULP/float64 ref) before any speed claim;
after any crash stop and blacklist. No private APIs, no sudo/system changes. Promote only reproducible ≥5%
speedup or clear correctness/capability gain.

1. **MPP cooperative epilogue fusion (M4 Max).**
   - Kernels: (a) decomposed GEMM→device C, separate bias+GELU kernel; (b) MPP `matmul2d` 64×64/64×32 tile,
     `execution_simdgroups<4>`, destination `cooperative_tensor`; read destination via
     `get_multidimensional_index`/`is_valid_element`, apply bias+GELU in registers, store once. Also (c) one
     fused op (bias only).
   - A/B at D=512/1024/2048, K=D, fp16 and bf16 operands, fp32 accum; R≥30 interleaved medians + CI; check
     against float64 from exact rounded inputs; gate: bitwise/≤ tolerance; record TFLOP/s and %.
   - Also query per-lane layout (`get_capacity`, `is_valid_element`, `get_multidimensional_index`) and dump
     to verify M4 layout; test `is_compatible_as_left_input` path with two chained matmuls (QK→PV) small
     S=256/1024 and compare vs threadgroup-store fallback; check `reduce_rows` max identity with negative
     rows (expect 0 bug if default omitted).
   - Safety: MPP compiled `-std=metal4.0`, `languageVersion=.version4_0`; requiredThreadsPerThreadgroup
     matching dispatch via MTL4Compiler; no static slices on partial edges.

2. **MPP int4b/uint4b correctness + speed + packing (M4 Max).**
   - Host: pack a known `[K,N]` matrix low-nibble-first, two codes/byte; test N=64/96/128/256/384, K=32/64/256,
     signed vs unsigned. Two views: (a) `MTLTensorDescriptor` dataType Int4/UInt4 with explicit strides
     (256-element row stride, 128 B offset) wrapped via `makeTensorWithDescriptor:offset:`; (b)
     `tensor_inline` over uint8 buffer reinterpreted as `int4b_format` (john-rocky recipe).
   - Kernels: `half × int4b → float` and `half × uint4b → float`; compare to fp16×fp16 MPP at same shape;
     verify output vs float64 from exact dequantized codes. Test element read `(int)Wi[n,k]` to confirm
     unsigned behavior.
   - Accuracy probe for accumulator: int8×int4→int32 hostile K with values >2^24 and small additions; compare
     to exact int32 (check M4 Pro rounding claim). Measure with `-fmetal-math-mode=safe`/precise where exact.
   - Safety: int4b runtime untested here; start with 16×32 tiles and N=128; no large allocations.

3. **Metal 4 submission + visibility/barrier ablation (M4 Max).**
   - A/B classic `MTLCommandQueue` vs `MTL4CommandQueue` on 8-dispatch synthetic decode step (rmsnorm +
     silu_gate_residual, 4 layers × 2), prebuilt argument tables/residency set/allocator; sync and 3-slot
     pipelined; record encode mean, p50/p95/p99, allocator `allocatedSize` after 200 resets.
   - Visibility matrix on a dependent chain A→B→C (each reads previous output): intra-encoder barrier with
     `Device`, `None`, `ResourceAlias|Device`; fence-pair (expect wrong/zeros inside one encoder); verify
     outputs bit-exact vs classic and record timing. Then independent 32-dispatch micro-layer with no
     barriers vs `Device` vs `None`, measure overlap ratio.
   - Argument table mutation: pre-populated table reused for two ping-pong buffer sets; mutate between
     dispatches vs separate tables; verify no race. Parallel encode: 2 CPU threads each with own allocator,
     CB, argument table, committing in one `commit:count:2`; verify bit-exact and encode scaling.
   - Feedback: attach `MTL4CommitOptions` feedback handler, record error/GPUStart/End, test error path (e.g.
     deliberate timeout/out-of-bounds in separate tiny process) to map error enum; measure feedback overhead
     A/B (with/without handler) — mark `[unverified]` until measured.
   - Safety: residency set attached; no >32 sets; one MTL4Compiler; macOS 26 resident bytes ≤95%
     recommendedMaxWorkingSetSize; short loops synced periodically.

4. **bytesNoCopy/mmap vs MTLIO vs copy (M4 Max).**
   - 64–256 MiB file, page-aligned mmap, round outward to 16 KiB, wrap canonical RW slab once with
     `newBufferWithBytesNoCopy` + offset; compare: (a) POSIX read+memcpy to shared buffer, (b) batched MTLIO
     16 loads, (c) mmap+memcpy, (d) zero-copy read with pages warmed (touch CPU or prior GPU read), (e)
     cold file pages (fresh file / evict via new mmap of separate file; avoid system cache purge without
     approval). Measure GPU read kernel GB/s and end-to-end load ms; verify CRC.
   - Correctness/traps: misaligned pointer behavior (expect nil or not reliable — do not rely); mmap length
     beyond EOF → expect GPU command abort (do in isolated tiny process, last); RO-wrapped page GPU write →
     check silently dropped; two VAs same physical pages → check stale reads vs one buffer; `ResourceAlias`
     visibility test. Check `phys_footprint`/wired growth for huge sparse wrap.
   - Safety: no `mlock`, no purge/madvise system-wide; buffers ≤1 GiB; stop on GPU error.

5. **bf16 numerics + cast miscompile (M4 Max).**
   - Kernels: MPP `matmul2d` bf16×bf16→float and simdgroup_bfloat8x8→float; compare vs float64 from
     bf16-rounded inputs and vs fp16 path on random + hostile values (near 1.0, subnormal, large+small
     accumulation K=128/1024). Measure max ULP/abs error, NaN/Inf/denormal behavior, timing.
   - Cast bug probe: kernel doing `bfloat b = (bfloat)(float x)` in an MPP/fragment-like kernel with a
     surrounding float read; check 1.0, 0.0, 1e-8, subnormals; compare with explicit integer RTNE cast
     `bits += ((bits>>16)&1)+0x7FFF; bits >>= 16`. Test both `-fmetal-math-mode=fast` and safe/precise.
   - Function constants/static extents: same GEMM kernel with (a) dynamic slices, (b) static slices on
     aligned shapes, (c) static slices on partial edge (expect OOB/page fault — do last in isolated process),
     (d) function-constant aligned vs ragged pipelines. Measure TFLOP/s and inspect `agx-disasm info`
     registers/spills; verify `requiredThreadsPerThreadgroup` with MTL4Compiler vs legacy pipeline
     (multi-tile correctness).

6. **MTL4CounterHeap vs legacy timing (M4 Max).**
   - 32-dispatch micro-layer: unsampled wall + shared event; Metal 3 sample buffer (2 and 64 samples);
     MTL4 CounterHeap `Precise` 33 samples and 2 samples; `Relaxed` 33 samples; resolve after shared-event
     wait; calibrate with `SampleTimestamps`; compare GPUStart/End from `MTL4CommitFeedback`.
   - Record per-sample overhead, span vs sum, zeros/errors; verify no invalid/zero timestamps; confirm
     `invalidateCounterRange`→0; test GPU-timeline resolve in blit stage with barrier. Gate: no zeros,
     monotonic order, overhead numbers.

7. **MTL4Archive/serializer cold-start + runtime (M4 Max).**
   - 16 real-sized kernels with fresh names; fresh subprocess per run; cold compile vs legacy
     `MTLBinaryArchive` vs MTL4 serializer `CaptureBinaries`; measure cold total, serialize time, archive
     size, warm load time, lookup miss fallback, bitwise output. Test descriptor reorder cache miss; test
     concurrent capture with shared function (bounded, separate process) to confirm crash/workaround; test
     archive open RSS for multiple archives; keep archive small (<256 MiB).

8. **MTL4CounterHeap/CommitFeedback / placement heap allocator (M4 Max).**
   - Placement heap 16 MiB, 2000 alloc/free 256 KiB device vs suballoc; alias/purgeable round-trip; verify
     offsets; teardown `removeAllocation`+commit+drain CB. Small, safe.

9. **Optional/experimental only:** `simdgroup_async_copy` hand-written AIR (use `metal -emit-llvm -S`,
   `metal-as`, `metallib`; test 2D 12-arg shape; measure vs manual cooperative float4 load; expect silent
   no-op if shape wrong; keep isolated); placement sparse >RAM (defer; high risk); int4b runtime after
   recipe 2.

---

## 10. Sources (URLs)

Apple / primary:
- MSL 4.1 spec: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
- Metal Feature Set Tables (Oct 23 2026): https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
- MPP Programming Guide (2026-03-16): https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf
- WWDC25 205 (Metal 4 core API): https://developer.apple.com/videos/play/wwdc2025/205/
- WWDC25 254 (Explore Metal 4 games): https://developer.apple.com/videos/play/wwdc2025/254/
- WWDC25 262 (Metal 4 ML): https://developer.apple.com/videos/play/wwdc2025/262/
- WWDC26 330 (Optimize custom ML operations with Metal tensors): https://developer.apple.com/videos/play/wwdc2026/330/
- WWDC26 359 (real-time neural rendering pipelines): https://developer.apple.com/videos/play/wwdc2026/359/
- WWDC26 357 (agentic game porting / gpucapture/gpudebug): https://developer.apple.com/videos/play/wwdc2026/357/
- WWDC26 388 (Metal performance issues / metalperftrace / StateReporting): https://developer.apple.com/videos/play/wwdc2026/388/
- WWDC26 Metal guide: https://developer.apple.com/wwdc26/guides/metal/
- Game Porting Toolkit 4 skills: https://github.com/apple/game-porting-toolkit/tree/main/game-porting-skills/skills (translating-to-metal4-api, managing-metal4-synchronization, creating-metal4-shader-pipelines, managing-metal4-resources, presenting-metal-drawables)
- Apple docs barrier ordering: https://developer.apple.com/documentation/metal/mtl4commandencoder/barrierafterqueuestages:beforestages:visibilityoptions:
- Apple docs MTL4CommitFeedback: https://apple-docs.everest.mt/docs/metal/mtl4commitfeedback/
- Apple docs lookupArchives: https://apple-docs.everest.mt/docs/metal/mtl4compilertaskoptions/lookuparchives/
- Apple docs MTL4Archive: https://apple-docs.everest.mt/docs/metal/mtl4archive/
- Apple docs inline ML operations: https://apple-docs.everest.mt/docs/metal/running-inline-ml-operations-in-a-shader-with-metal-4/
- Local SDK headers (Xcode 26.6): `MTL4ArgumentTable.h`, `MTL4CommandAllocator.h`, `MTL4CommandQueue.h`, `MTL4CommitFeedback.h`, `MTL4Counters.h`, `MTL4Archive.h`, `MTL4PipelineDataSetSerializer.h`, `MTLTensor.h`, `MPPTensorOpsMatMul2d.h`, `__impl/MPPTensorOpsMatMul2dImpl.h`, `__impl/MPPTensorOpsAvailability.h`.

Third-party / research:
- Rigel (arXiv 2606.12765): https://arxiv.org/abs/2606.12765 · https://arxiv.org/html/2606.12765 · blog https://ramchandk.com/blog/rigel-apple-m4-metal-tensor
- Apple AI Guides (hbmartin): https://hbmartin.github.io/Foundation-Models-and-Core-AI-and-MLX-skills/part-11-metal-and-tensorops/references/01-tensorops-and-quantized-operands/ and .../02-cooperative-tensors-and-flash-attention/
- tmc/apple examples: metal4-ml-compute, dispatch-profiler, pipeline-cache-bench, fast-weight-loader, compressed-weight-stream, async-prefetch-ring, heap-kv-allocator, icb-decode-graph (https://github.com/tmc/apple/tree/main/examples/metal) · x/metal4 https://pkg.go.dev/github.com/tmc/apple/x/metal4 · x/metalcounters https://pkg.go.dev/github.com/tmc/apple/x/metalcounters
- Helion PRs: #4901 https://github.com/pytorch/helion/pull/4901 · #4921 https://github.com/pytorch/helion/pull/4921 · #4922 https://github.com/pytorch/helion/pull/4922 · #4885 https://github.com/pytorch/helion/pull/4885 · #4878 https://github.com/pytorch/helion/pull/4878 · #4714 https://github.com/pytorch/helion/pull/4714
- llama.cpp: #16634 https://github.com/ggml-org/llama.cpp/pull/16634 · #20962 https://github.com/ggml-org/llama.cpp/pull/20962 · #27461 https://github.com/ggml-org/llama.cpp/pull/27461 · #29869 https://github.com/ggml-org/llama.cpp/pull/29869 · #29570 https://github.com/ggml-org/llama.cpp/pull/29570 · commit 87f816e https://github.com/ggml-org/llama.cpp/commit/87f816e87f35f91c8a6f7e561b1f1a7899bee254 · discussion #4167 https://github.com/ggml-org/llama.cpp/discussions/4167
- M4 0.6.0 note: https://note.com/hacklog_stealth/n/nc6dfde6e4ee0
- MLX issues/PRs: #3539 https://github.com/ml-explore/mlx/issues/3539 · #3534 https://github.com/ml-explore/mlx/issues/3534 · #4627 https://github.com/ml-explore/mlx/issues/4627 · #4712 https://github.com/ml-explore/mlx/pull/4712 · #4641 https://github.com/ml-explore/mlx/pull/4641
- Precisit: https://precisit.com/en/blog/apple-matrix-formats/ · repo https://github.com/precisit/apple-matrix-capabilities
- scratchy #118: https://github.com/AI-native-Systems-Research/scratchy/issues/118 · commit 8822b93: https://github.com/AI-native-Systems-Research/scratchy/commit/8822b93c07ced584f1703deaae4a96da81688886
- lastowl mtlattn: https://github.com/lastowl/mtlattn/blob/main/docs/PERFORMANCE.md
- john-rocky tensorops: https://github.com/john-rocky/coreai-model-zoo/blob/main/knowledge/tensorops-quantized-kernels.md
- Tungsten M5: https://tungsten-lang.org/articles/metal4-matmul2d-on-m5-max
- PyTorch MPS gist: https://gist.github.com/SrihariSr/f8119cd70be1e4d4c9c8a0b5bf483edb
- Amanita LoRA: https://amanitaproject.com/posts/2026-07-29-metal-gemm-kernels-for-lora-training/
- Forge RESEARCH: https://git.spboucher.ai/forge/blob/main/RESEARCH.md
- metalworking: https://metalworking.vercel.app/book/08-one-kernel-many-shapes/ · https://metalworking.vercel.app/book/26-when-it-is-still-slow/
- ZINC: https://zolotukhin.ai/blog/2026-04-01-bringing-zinc-to-apple-silicon/
- hiraditya: https://hiraditya.github.io/posts/apple-has-the-silicon-not-the-language/
- ds4 #172: https://github.com/antirez/ds4/issues/172
- StackOverflow mmap/bytesNoCopy: https://stackoverflow.com/questions/74454489/how-to-correctly-use-mmap-and-newbufferwithbytesnocopy-together
- MetalWatch UMA: https://metalwatch-vi.github.io/playbook/guides/mach-vm-uma/ · runtime guide: https://metalwatch-vi.github.io/playbook/guides/darwin-io-tdp-runtime/
- localvm research: https://git.spboucher.ai/localvm-research/blob/main/research/state_of_the_art.md
- nxnative: https://nx-native.com/docs/reference/frame-rate · issues #342 https://github.com/seedds/nxnative/issues/342 · #1805 https://github.com/seedds/nxnative/issues/1805 · #4081 https://github.com/seedds/nxnative/pull/4081
- MacGameFix #393: https://github.com/MathiasKowoll/MacGameFix/pull/393
- iCube #249: https://github.com/Provenance-Emu/iCube/pull/249
- Apple forum FB25478288 / Aeonitis repro: https://github.com/Aeonitis/metal4-capture-race
- Subho async copy M4: https://ighoshsubho.bearblog.dev/reverse-engineering-apples-simdgroup-async-copy-on-m4/
- agx-disassembler: https://github.com/xLPMG/agx-disassembler
- metal-perf: https://github.com/computer-graphics-tools/metal-perf
- dougallj/applegpu: https://github.com/dougallj/applegpu
- go-macos/metallib: https://github.com/go-macos/metallib
- Metal.jl hacking: https://metal.juliagpu.org/stable/developers/hacking/
- Modular #7181: https://github.com/modular/modular/issues/7181
- BaseRT arXiv 2607.00501: https://arxiv.org/abs/2607.00501 · M5 follow-up 2607.19438: https://arxiv.org/html/2607.19438
- vllm-mlx arXiv 2601.19139: https://arxiv.org/abs/2601.19139
- MXFP4 INT8 arXiv 2611.00486: https://arxiv.org/html/2611.00486v1
- wgpu #9414: https://github.com/gfx-rs/wgpu/issues/9414 · wgpu #10867: https://github.com/gfx-rs/wgpu/issues/10867
- ocannl #1836: https://github.com/ahrefs/ocannl/issues/1836
- Mesa KK_WORKAROUND_11 / FB22683138 (via METAL-WEB.md)
- Prior local: `probes/results/METAL-WEB.md`, `probes/results/METAL-UNDOC.md`, `probes/results/GPU.md`, `probes/results/METAL-STATIC.md`.
