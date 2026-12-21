```text
id:         R-METAL-PERF2-WEB
level:      L4
module:     ix-research
status:     closed
owner:      research-swarm (web/primary-source survey)
depends:    R-METAL-WEB, R-METAL-UNDOC
produces:   probes/results/METAL-PERF2-WEB.md (deeper survey, tags, URLs, ranked candidates, probe recipes)
acceptance: web/primary-source survey of deeper undocumented Metal performance features on M4 Max for LLM inference; ranked top candidates by value × safety; concrete probe recipes; no GPU execution, no existing file edits, no commits
branch:     —
```

# GAP-METAL-PERF2-WEB — findings

Status: **closed** (research only). Full detail, tables, URLs, tags: `probes/results/METAL-PERF2-WEB.md`.
Method: Apple docs/WWDC25+26/spec/feature tables/MPP guide + local macOS 26.5.2/Xcode 26.6 SDK headers +
2026 GitHub issues/PRs/arXiv/blogs + existing local `[M]` results quoted from `METAL-UNDOC.md`/`GPU.md`.
No runtime, no GPU work, no benchmarks, no existing file edits, no commits. Third-party measured numbers are
labelled `[S]` (reported source, not reproduced here); no new `[M]` numbers.

## Key findings

- **MPP cooperative_tensor on M4 Max is a modest epilogue/register win, not a prefill accelerator.** Rigel
  (M4 Max): MPP fp16 14.8 TFLOP/s at 2048³, only 1.05–1.21× tuned `simdgroup_matrix`; fp8 0.87–0.94× fp16;
  fusing bias+GELU in a cooperative destination wins **+12.9% at 1024³, +6.5% at 2048³** (+20.3% at 512³);
  fused FlashAttention loses 3.6–9× at S≤8192. `[S]` Rigel. Our `[M]` agrees: MPP bf16 15.16 vs fp16 15.24
  TFLOP/s at 4096³ (METAL-UNDOC.md). Stock llama.cpp 0.6.0 disables the Tensor API on pre-M5 (M4); its M4
  win is few-row 8×8 simdgroup MMA (#29869): 8-stream batched decode 36.8→95.3 tok/s (2.59×) on M4 mini. `[S]`
- **Cooperative-tensor fusion constraints are sharp:** inputs require single-SIMD-group scope, source must be
  a matmul2d destination, rank 2, static K, no transpose, runtime `is_compatible_as_left/right_input` guard
  with threadgroup fallback; `reduce_rows`/`reduce_columns` default identity is always `sum_identity` (0) even
  for max/min (silent negative-max clamp) — pass explicit identity. Static slices skip bounds checks and can
  page-fault on partial edges. `requiredThreadsPerThreadgroup` via MTL4Compiler is mandatory for cooperative
  kernels (legacy pipeline silently mis-dispatched on M5 Max). `[S]` headers, Apple AI Guide, Helion #4921,
  scratchy #118, Tungsten. Helion M5 Max: row values in registers 17→6 barriers, 25→18 KB threadgroup,
  219.4→214.8 µs; barrier removal 6→3/key step, 233→227 µs; M4 Max per-tile completion 18.0 vs 22.2 µs. `[S]`
- **MPP int4b/uint4b is right-operand-only, packed 2 codes/byte low-nibble-first, block size 32, no scale
  arg; on M4 there is no native low-precision throughput win.** Local Xcode 26.6 headers expose `int4b_format`
  (prior local compile rc=0); Helion reports Xcode 27 headers gate it to deployment target 27.0. Packing:
  N%128 for implied strides, K%32, 128-byte stride/offset, element reads unsigned `[0,15]`. M4 Max correctness
  validated (cos-sim 1.0 half×int4b uniform) `[S]` john-rocky; **M4 Pro MPP int8 accumulates through float and
  rounds int32 past 2^24** `[S]` Helion #4921. M5/M6 throughput int8×int4b 1.5–1.8× fp16, half×int4 ≈1.0×
  `[S]` Precisit/scratchy; expect ≈fp16 or slower on M4. Helion #4901 M5 Max W4A8 1888→1752 µs, W4A16
  2820→2491 µs. `[S]`
- **Metal 4 host stack deeper rules:** argument tables snapshot at dispatch and may be mutated between
  dispatches; one table per encoding thread for parallel encode; one allocator per open CB, not thread-safe,
  reset only after GPU completion; 3-allocator ring with shared event. M4 Max tmc: sync p50 337.4→206.1 µs,
  p99 596.6→348.8, encode 74.2→51.2, pipelined 72.7→71.5 µs, allocator flat 582,256 B over 200 resets. `[S]`
  Our `[M]` 8-dispatch sync 142.1→71.0 µs (2.00×). **Fences inside one MTL4 compute encoder do not order
  dispatches** (deterministic zeros, M5 Max); `None` visibility beat `Device` on M5 decode (9.8/14.7/19.0 vs
  10.1/15.6/20.9 ms TPOT) but Apple requires `Device` for write→read — validate bit-exact on M4 Max.
  Independent dispatches overlap 7.0× (74.38 vs 520.29 µs) `[S]` tmc. `[S]` scratchy #118/8822b93, Apple GPT.
- **Zero-copy `bytesNoCopy`/mmap is great when warm, dangerous cold.** M4 Air GPU read 106.0 GB/s vs warm
  106.3 (0.997), memcpy 48.9 GB/s `[S]` hiraditya. M4 Max 128 GB ds4: zerocopy+flush K=4 69.3 ms/layer vs
  memcpy+sync 120.8 ms, but cold mmap pages serialized GPU faults on real 512-token prefill: 2.82 vs 17.5
  tok/s CPU NEON; pre-resident phases 125 tok/s at 16k; wired limit ~96 GiB, phase swap 20–25 s `[S]`.
  Hardware trap: AGX caches not coherent across two MTLBuffer VAs aliasing same physical pages (60–64/64 stale
  reads vs 0/64 one buffer); wrap canonical 16 KiB-aligned RW slabs once, pass offsets; RO wrap silently drops
  GPU writes; mmap past EOF aborts GPU command (IOAF -536870211). MTLIO batched 9.74× `[M]` / 23.67 GiB/s `[S]`;
  compressed .mtlio only 0.55–1.16 GiB/s (out-of-core ring only). Placement heap 13.4× cheaper alloc/free `[S]`;
  placement sparse has no M4 LLM evidence. `[S]/[M]`
- **bf16 is native and ~fp16 speed on M4 MPP (`[M]` 15.16 vs 15.24 TFLOP/s), but implicit float→bfloat casts
  are miscompiled in some fragment kernels** (1.0 reads as 2^-7; 8/120 8×8 configs, 23/120 16×16; scalar/0-dim
  cast becomes 0 when also read as float; 2080/4096 wrong) — use explicit integer RTNE casts in exact mode.
  MSL spec: float→bfloat RTNE, bfloat→float lossless, arithmetic correctly rounded, denormals may flush.
  MPP accumulator ≥fp32 (Rigel). `[S]` MSL 4.1, Helion #4878/#4714, Rigel. Function constants/static extents
  remove bounds checks/dead branches (MLX align_M/N/K, llama.cpp mask constants; Apple MPP guide); static slice
  on partial edge is OOB. No M4 speedup number found `[unverified]`. G16 disassembly: `agx-disassembler` (M4
  Max g16s verified, MPP kernels, CFG/stalls/regs) + `metal-objdump`/`air-objdump`/`metal-tt` + `metal-perf`
  (Xcode 27 gpucapture/gpudebug). `dougallj/applegpu` is G13 only. `[S]`
- **New 2026 / undocumented:** Metal 4.1 (fp8/fp4/int2, E8M0 scale plane 32×1 right-operand-transposed,
  relaxed barriers 1.76× cheaper, persistent kernels) is macOS 27 + Xcode 27 only; not on 26.5.2. On M4 fp8 is
  0.87–0.94× fp16. Undocumented `simdgroup_async_copy` still lowers on M4 via hand-written LLVM IR +
  `metal-as` + `metallib`; frontend blocks `air.*` asm labels; new `air.async_wg_copy` unlowered on M4; wrong
  arg shape silently no-ops; M4 async caps ~950 GB/s / 4.7 µs latency vs manual float4 load 1454 GB/s. `[S]`
  Rigel, scratchy #118, Subho, WWDC26 330/357/388.
- **Timing/archives:** `MTL4CounterHeap` precise timestamps add +4.121 µs/sample (33-sample 520.29 µs vs
  2-sample 392.54 µs) vs Metal 3 +1.861 µs/sample; `Relaxed` lowest overhead but samples at encoder
  boundaries; legacy `MTLCounterSampleBuffer` zeros/races on macOS 26 (wgpu #9414). `[S]` tmc. Archive cold
  start ~162× `[M]` (134.67 ms→0.83 ms) / 184.6× `[S]` tmc; pitfalls: concurrent serializer capture crash
  FB25478288, >2 GiB legacy archive serialization wrap crash (iCube #249), `MDB_MAP_FULL` consolidation loss
  (nxnative #1805), archive mmap RAM 1.9 GB/395 files (mullion #623), archive misses need compile fallback.
  `MTL4CommitFeedback`: host-time GPUStart/End, error latch/allocator tickets, no PageFault enum (page fault =
  Internal=6), not thread-safe options. `[S]`

## Ranked top candidates (value × safety; details in METAL-PERF2-WEB.md §8)

1. Metal 4 submission stack hardening + visibility/barrier ablation — 20 (5×4)
2. Batched MTLIO weight load + warm zero-copy mmap (canonical slabs, offsets) — 20 (4×5)
3. bf16 exactness hygiene (explicit RTNE casts) + native bf16 MPP/simdgroup — 16 (4×4)
4. Function constants + static extents + requiredThreadsPerThreadgroup/MTL4Compiler path — 16 (4×4)
5. MTL4Archive/serializer cold-start + archive runtime hygiene — 12 (3×4)
6. MPP cooperative_tensor epilogue fusion / in-register dequant (only where MPP already used) — 12 (4×3)
7. MTL4CounterHeap timing + MTL4CommitFeedback fault/allocator tickets — 12 (3×4)
8. Placement heap for KV/scratch suballocation — 9 (3×3)
9. MPP int4b/uint4b + host MTLTensor packing (experimental on M4) — 6 (3×2)
10. G16 ISA/disassembly + static codegen inspection — 10 (2×5)
11. Undocumented simdgroup_async_copy via hand-written AIR — 3 (3×1)
12. Placement sparse >RAM paging / out-of-core KV — 2 (2×1)
13. Metal 4.1 fp8/fp4/int2/scale planes/persistent kernels — 2 (1×2) (not on macOS 26)

## Probe recipes (in METAL-PERF2-WEB.md §9; not run here)

All via `probes/harness/ixprobe` GPU lease, tiny buffers, interleaved A/B, bitwise/float64 correctness gate,
short runs, stop on error. Recipes: (1) MPP cooperative epilogue fusion A/B + layout query + chained matmul;
(2) MPP int4b/uint4b packing/correctness/speed + int32 >2^24 accumulator; (3) Metal 4 submission +
Device/None/ResourceAlias/fence ablation + arg-table mutation + 2-thread encode + feedback; (4)
bytesNoCopy/mmap vs MTLIO vs copy (warm vs cold, alignment, RO/alias traps); (5) bf16 accuracy + implicit-cast
miscompile + static-extent/function-constant/requiredThreadsPerThreadgroup; (6) MTL4CounterHeap vs legacy
timing; (7) MTL4Archive/serializer cold-start + crash/lookup/memory; (8) placement heap allocator; (9)
optional async-copy AIR and placement sparse.

## What remains

No runtime verification (by instruction). Highest-value short probes for the runtime pass: M4 Max
VisibilityOptions `Device` vs `None` bit-exactness + timing; bf16 MPP vs float64 + implicit-cast miscompile;
MPP epilogue fusion on our shapes; MPP int4b packing/correctness + int32 accumulator; bytesNoCopy cold vs
warm vs MTLIO; CounterHeap relaxed/precise overhead; archive cold-start for our kernels.
