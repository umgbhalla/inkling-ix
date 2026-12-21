```text
id:         R-METAL-WEB
level:      L4
module:     ix-research
status:     closed
owner:      research-swarm (web/primary-source survey)
depends:    —
produces:   probes/results/METAL-WEB.md (URLs, tags, ranked candidates)
acceptance: web/primary-source survey of Metal 4 / Apple Silicon GPU features useful for LLM inference; top 10 ranked by expected value × safety; no GPU/Metal execution, no existing files edited, no commits
branch:     —
```

# GAP-METAL-WEB — findings

Status: **closed** (research only). Full detail, tables, URLs and tags: `probes/results/METAL-WEB.md`.
Method: Apple docs/WWDC/spec/feature tables/MPP guide + local macOS 26.5.2 SDK headers + tiny offline
`xcrun metal -std=metal4.0 -c` compile check (CPU only) + GitHub issues/PRs/arXiv/Apple forums. No runtime,
no GPU work, no benchmarks. All third-party measured numbers are labelled `[S]` (reported source, not
reproduced here), not `[M]`.

## Key findings

- **Local compile check corrects GPU-03's bf16 conclusion.** MSL type is `bfloat` (not `bfloat16`/`bfloat16_t`).
  Local toolchain 32023.883, `-std=metal4.0`: `bfloat`, `simdgroup_bfloat8x8` MMA, MPP `matmul2d` bfloat, and
  MPP `half × int4b_format → float` all compiled rc=0; `__HAVE_BFLOAT__==1` and `__HAVE_TENSOR__==1`. `[S]`
  Runtime on M4 Max is `[unverified]` and should be re-probed. Feature tables list bfloat Apple6+; Tech Talk
  111432: MPP bfloat tensors 26.1, cooperative-tensor matmul inputs 26.3, int4/uint4 tensors 26.4.
- **Metal 4.1 fp8/fp4/MX scale planes require macOS 27 + Xcode 27.** Xcode 26.6 emits MSL 4.0. On M4 Max,
  Rigel measures fp8 MPP at 0.87–0.94× fp16 throughput (emulated on shader cores). `[S]`
- **M4 Max has no dedicated matrix hardware for TensorOps.** Rigel: fp16 MPP 14.8 TFLOP/s at 2048³, only
  1.05–1.21× over tuned `simdgroup_matrix`; epilogue fusion via `cooperative_tensor` wins +6.5–12.9% in-cache;
  scalar FlashAttention and small-tile fused attention lose 3.6–9×. Our GPU-04 `[M]` agrees (13.93 TF at 1024³).
- **Best safe M4 Max practical lever is host submission overhead.** Third-party M4 Max `metal4-ml-compute`:
  reusable allocator/buffer + pre-populated `MTL4ArgumentTable` + queue `MTLResidencySet` gave encode 74.2→51.2 µs,
  sync decode step p50 337.4→206.1 µs, p99 596.6→348.8 µs, pipelined 72.7→71.5 µs, bit-identical to Metal 3.
  Component attribution is `[unverified]`; requires explicit residency + barriers (Metal 4 resources untracked).
- **Cold-start archive lever is large.** M4 Max `pipeline-cache-bench`: 16 kernels fresh-subprocess pipeline load
  1.377 s → 9.11 ms (`MTLBinaryArchive`, 151×) and → 2.39 ms (`MTL4PipelineDataSetSerializer` + `MTL4Archive`,
  184.6×); archives ~228 KiB; 16/16 bit-identical outputs; add compile fallback for OS/GPU archive misses. `[S]`
- **Weight loading:** M4 Max `MTLIOCommandQueue` batched 16 concurrent loads = 23.67 GiB/s vs 4.16–7.61 GiB/s
  POSIX paths; compressed `.mtlio` only 0.55–1.16 GiB/s (use only for out-of-core; overlapped ring 2.72× wall,
  8× memory reduction, bit-identical). `[S]` third-party.
- **Exactness controls:** MSL defaults fast math; `safe` still allows FMA contraction. Exact plan needs
  `mathMode=.safe`, `mathFloatingPointFunctions=.precise`, `-ffp-contract=off` / `#pragma METAL fp contract(off)`,
  explicit `languageVersion=.version4_0`. Measured M4/M4 Max costs: precise functions +14%, safe +48% (wgpu
  M4); contraction-off 1.02× on f32 matmul / 1.69× ALU chain (ocannl M4 Max). `[S]` third-party.
- **Pitfalls:** `languageVersion` defaults from deployment target → minos-14 binaries silently get Metal 3.2
  and lose `mpp` (llama.cpp #27473/#27461, LM Studio #2040); multiple concurrent `MTL4Compiler` instances corrupt
  heap on macOS 26.5 (Mesa KK_WORKAROUND_11/FB22683138, fixed 27 beta 5) — share one per device; concurrent
  capture into one `MTL4PipelineDataSetSerializer` crashes (Apple forum FB25478288); legacy
  `MTLCounterSampleBuffer` timestamps zero/race on macOS 26 (wgpu #9414, reproduced M4 Max) — use
  `MTL4CounterHeap`; MLX #3539 residency-set OOM on M4 Max 36 GB; `simdgroup_async_copy` is dead/removed;
  `simdgroup_matrix` 16×16 is not public MSL; `requiredThreadsPerThreadgroup` needed for cooperative kernels.

## Top 10 candidates (value × safety; details in METAL-WEB.md §4)

1. Metal 4 submission stack (arg table + residency set + reusable allocator/buffer ring) — 20 (5×4)
2. MSL exactness controls (`safe` + `precise` + contract off + explicit `version4_0`) — 20 (4×5)
3. MPP `matmul2d` + cooperative-tensor epilogue/input fusion — 12 (4×3)
4. Native `bfloat` / `simdgroup_bfloat8x8` / MPP bfloat — 12 (4×3)
5. Pipeline archive cold cache (`MTL4Archive` + serializer + one shared compiler) — 12 (3×4)
6. Batched/async `MTLIOCommandQueue` loading (+ out-of-core ring only if >RAM) — 12 (3×4)
7. `MTL4CounterHeap` timestamps (relaxed default) + `MTL4CommitFeedback` fault latch — 12 (3×4)
8. Placement heap aliasing/purgeable for KV/scratch — 8 (2×4)
9. Zero-copy buffer-backed `MTLTensor` views + optional CoreML ML encoder path — 8 (2×4)
10. Exploratory MPP `int4b_format`/`uint4b_format` + cooperative dequant inputs — 6 (3×2)

Not recommended now: sparse placement buffers, `MTLTextureViewPool`, dynamic/IR linking, multi-queue overlap
without measurements, Metal 4.1 features on macOS 26.5.2, undocumented async-copy or 16×16 matrix intrinsics.

## What remains

No runtime verification (by instruction). Suggested short probes are listed in `METAL-WEB.md §5`:
bfloat/int4b compile-and-run gate; Metal 4 submission component ablation; exactness/contract AIR+bitwise test;
archive cold-start for our kernels; cold-cache loader comparison; MTL4CounterHeap zero/overhead validation.
