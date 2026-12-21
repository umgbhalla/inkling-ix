```text
id:         R-METAL-PERF2-MEMORY
level:      L4
module:     ix-research
status:     closed
owner:      research subagent (web/primary-source + SDK static survey)
depends:    R-METAL-PERF2-WEB, R-METAL-PERF2, R-METAL-UNDOC, R-GPU-11
produces:   probes/results/METAL-PERF2-MEMORY.md (M4/M4 Max UMA + Metal 4 memory deep-dive, tags, URLs, ranked probes)
acceptance: wide research on bytesNoCopy/mmap/VM, MTLIO rings, heap/aliasing/sparse/residency, bandwidth/roofline/cache/
            compression, scheduling/power; tagged [S]/[M]/[E]/[unverified]; concrete safe ixprobe recipes ranked by
            impact × safety; no GPU runtime, no existing file edits, no commits
branch:     —
```

# GAP-METAL-PERF2-MEMORY — findings

Status: **closed** (research only). Full detail, quotes, tables, URLs and probe specs:
`probes/results/METAL-PERF2-MEMORY.md`. No runtime/GPU work, no benchmarks, no existing file edits, no commits.
Local numbers quoted as `[M]` come from `METAL-PERF2.md`, `METAL-UNDOC.md`, `GPU.md`, `CO-TDP.md`,
`ROOFLINE-BASELINE.md`, `REV-01.md`. Third-party measurements stay `[S]` (reported, not reproduced).

## Key findings

- **`bytesNoCopy`/mmap wires the whole wrapped range on first GPU use; cold file-backed GPU reads are a trap.**
  M4 Max 128 GB: 8 GiB mmap view wired +8.2–10.3 GiB for 2 GiB touched; 2 MiB `pread` slot buffers wrapped no-copy
  wired ≤0.8 GiB (`[S] (TP)` ds4#638). Cold mmap end-to-end ~2.0 GB/s; 10×3 MiB cold experts 16.4 ms vs 4.95 ms
  `pread`-slots (`[S] (TP)` bloomery); real prefill 2.82 vs 17.5 tok/s CPU NEON (ds4#172). Warm bandwidth is at
  parity (`[M]` 451.4 vs 445.7 GB/s). Prefault/pread/MTLIO; `MADV_WILLNEED` is a reported no-op on XNU (M1 Max)
  vs a reported 2× win (M5 Air) — conflicting `[S] (TP)`; `F_RDADVISE` + `pread` pool is deterministic.
- **Residency sets: idle-unwire heartbeat + sharding are mandatory; over-wiring is equally fatal.** macOS 26/27
  drops idle GPU residency ~1–2 s (llama.cpp #17766 500 ms heartbeat/180 s keep-alive; MLX #4633 refresh env;
  MLX #4609 first compute 58→342 ms after 12 s idle `[S] (T3)`). MLX shards sets at 5% of recommendedMaxWorkingSetSize
  (≈2.6 GiB/set on this 64 GB M4 Max `[E]`), max 32 sets/queue. Monolithic queue set above ~13.7 GiB wired on
  M4 Pro 24 GB caused evict/rewire every submit: 3.4× slower fps, commit→start p50 36.8 ms (`[S] (T3)` MoltenVK#2890);
  oMLX #5996 decode 70→12 tok/s near threshold (`[S] (T3)`). MLX #5130: holding allocation mutex across
  `requestResidency()` livelocks under pressure — refresh asynchronously. MLX #3539: over-grown residency set
  aborts via `kIOGPUCommandBufferCallbackErrorOutOfMemory`, not graceful nil. Local `[M]`: recommended working set
  51.84 GiB (81% of 64 GiB), maxBufferLength 38.88 GiB, default `iogpu.wired_limit_mb=0`, 56 GiB sequential touch
  succeeded with 2.2 GiB swap (no simultaneous wired cap isolated).
- **Aliasing/coherence:** one canonical `MTLBuffer` per physical slab. MTL4 needs `VisibilityOptionDevice` for
  ordinary write→read, `ResourceAlias` only for simultaneously backed aliasing VAs (slower; placements-sparse
  shared tiles, `mach_vm_remap`) (`[S]` Apple GPTK heaps-views + header). Third-party M4 Max: AGX caches incoherent
  across two MTLBuffer VAs over same pages (60–64/64 stale vs 0/64) (`[S] (TP)` MetalWatch, single-source/unverified).
  Placement heap aliasing needs GPU completion + barrier; tracked heap serializes all sub-resources
  (`[S]` MTLHeap.h); `makeAliasable` only automatic heaps; heap in residency set wires whole heap (`[S]` GPTK).
- **Sparse + views:** Metal 4 placement sparse uses `MTLHeapTypePlacement` + `maxCompatiblePlacementSparsePageSize`,
  16/64/256 KiB pages, map/unmap via `MTL4CommandQueue.updateBufferMappings:` + `MTLStageResourceState` barrier;
  both sparse resource and heap must be resident; unbacked Tier1 reads=0, writes dropped (`[S]` headers/GPTK/WWDC25
  254). No M4 LLM evidence; poor fit for in-RAM KV vs preallocated pool. `MTLTextureViewPool` gives lightweight
  `MTLResourceID` slots over textures/buffers, no per-view allocation; header-only/TP evidence, no measured M4 LLM gain.
- **KV paging:** preallocate + in-place update (M4 Max: 0.22–0.24 ms/step) crushes concatenate (0.90→3.73 ms at
  512→4096 context) (`[S] (TP)` MLX docs). Keep KV in its own modest residency set or below threshold; never mark
  active KV volatile/purgeable (header: access while volatile/being changed undefined); volatile only for idle,
  recomputable prefix blocks; `setPurgeableState` on no-copy buffers works (`[S] (TP)`).
- **Roofline/cache:** 546 GB/s spec `[S]`; local sustained read 475–523, copy 436–440 GB/s, SLC knee 32–48 MB
  (read peak 827 GB/s @32 MB) `[M]`; independent STREAM Triad 478.6 GB/s (87.6%) `[S] (TP)`. Real decode: MLX 4-bit
  in-kernel 348–352 GB/s (64–65%); dense 27B llama.cpp 120–150 GB/s vs MLX 280 (`[S] (TP)`). No public L2/SLC
  cache/eviction-priority API for buffers; only CPU cache mode (write-combined for CPU-written/never-read only,
  not weights) and texture optimizations `[S]` headers. Residual GPU cache state slows a later CPU SLC traversal
  31% (64 MiB GPU footprint) / 63% (512 MiB), persists across storage modes/optimizeContents (`[S] (TP)` arXiv:2606.27098).
  GPU lossless/lossy compression is texture-only and disallowed for buffer-backed/shaderWrite/lossy+textureBuffer;
  not a weight/KV buffer lever `[S]` Apple docs.
- **MTLIO prefetch ring:** concurrent queue default, 64 queued CBs default, `maxCommandsInFlight=0`=system max;
  `loadBuffer` → MTLBuffer, `loadTexture` via pooled `MTLIOScratchBuffer`, compressed `.mtlio` slower (0.55–1.16 GiB/s
  `[M]`). Local warm batched 79.4 GB/s vs 8.15 GB/s POSIX (9.74×) `[M]`; cold NVMe TP 5.96 GB/s internal / 3.31 USB4
  on M3 Max, +1.6% vs 4-thread pread on M1 Ultra `[S] (TP)`. Use bounded K=2–4 slot ring with `MTLSharedEvent` for
  cold/out-of-core only; IO copies into DRAM and competes with compute (blit/compute overlap only 1.098× `[M]`).
- **Scheduling/power:** MTL4 ignores hazard tracking; unified compute encoder runs blit+dispatch concurrently unless
  barriers; `VisibilityNone` execution-only, `Device` flushes caches, `ResourceAlias` for aliased VAs; fence inside
  one MTL4 encoder does not order dispatches (use encoder barrier) `[S]` docs/THIRD-PARTY. Local MTL4 ring 142.1→71.0 µs
  sync (2.00×), 82.0→28.4 µs/step (2.89×) `[M]`. Memory-bound decode on M4 Max: GPU ~37 W + RAM 15.7 W vs prefill
  GPU 58–60 W + RAM 3.7–5.5 W (`[S] (TP)` llama.cpp#22745); Low vs High Power 1.45–3.8× decode (`[S] (TP)` kyu.co);
  clock bimodality on short kernels (`[S] (TP)` Rigel); local GPU MMA 77.5 W, ANE streaming −24.6% GPU read `[M]`.

## Ranked probes (all safe, via ixprobe GPU lease, ≤1.5 GiB, <5 s GPU, no sysctl/sudo/private APIs)

1. **Residency idle/heartbeat/sharding** (decode latency after idle; low risk): 0.5–1 GiB, 1 vs 4 sets, idle
   0/2/5/10 s ± async `requestResidency` tick; measure GPU p50/p99, `phys_footprint`, wired.
2. **Wire accounting / whole-range wiring** (budget; low–med): 1 GiB file mmap noCopy vs 2 MiB `pread` slots;
   `mincore`/wired/`phys_footprint` delta; GPU reads 32 MiB scattered vs full.
3. **Cold load paths** (cold prefill; low–med): 512 MiB F_NOCACHE file; `pread`+copy vs `pread` slot noCopy vs
   mmap noCopy ± `F_RDADVISE`/`MADV_WILLNEED` vs MTLIO; randomized arms, checksums, wall+GPU time.
4. **MTL4 visibility + heap alias correctness/cost** (safety/perf; low): None vs Device vs ResourceAlias on dependent
   dispatches (bitwise over ≥10^5), placement alias A→B, tracked vs untracked heap serialization.
5. **Cross-VA alias coherence** (design law; low): 64 MiB anon mmap wrapped twice; GPU write A/barrier/read B vs
   same-buffer control + ResourceAlias. Confirms or refutes MetalWatch claim on M4 Max.
6. **MTLIO ring overlap with compute** (cold/out-of-core; low): 512 MiB–1 GiB file, 32–64 MiB chunks, K=1/2/4 slots,
   concurrent queue depths; overlap vs sequential; pooled scratch for a 64×64 `loadTexture`.
7. **SLC cold-ring roofline + residual CPU cache state** (model accuracy; low): re-run bw2 knee + cold ring;
   reproduce 31–63% post-GPU CPU penalty on this M4 Max.
8. **Power/clock rails** (probe hygiene; low): memory-bound stream/GEMV vs compute-bound 2048³ MMA, 2–3 s interleaved,
   IOReport Energy Model + GPU Stats, record powermode/AC/thermal; no mode switching.
9. **Purgeable KV states** (memory reclaim; low–med): volatile→nonvolatile on idle/recomputable buffers, check Empty
   handling; never access while volatile; heap purgeable state.
10. **TextureViewPool + feature queries** (plumbing; low): 256–1024 slots over 128 MiB KV buffer, create/update
    cost + read kernel; query `supportsPlacementSparse`, `sparseBufferTier`, `sparseTextureTier` only.
11. **Placement-sparse probe** (only if queries say Tier1+placement; med): 64 MiB heap, 8×64 KiB tiles map/write/
    barrier/read/unmap latency; not for core KV unless clearly better than preallocated pool.
12. **Shared/no-copy CPU↔GPU coherence + write-combined** (hygiene; low): write before commit, read after completion,
    checksums; write-combined perf only on write-mostly rings.

## Deliverables / safety
- Written (new files only): `probes/results/METAL-PERF2-MEMORY.md`, `packets/R-METAL-PERF2-MEMORY.md`.
- No GPU runtime, no kernel-panic-risk APIs run, no existing files modified, no git commit, no system settings changed.
- Hand-off: top probes for ix-metal runtime pass are #1 (residency heartbeat), #2/#3 (wiring/cold-load), #4/#5
  (visibility/alias correctness). Budget each ≤1.5 GiB and <20 s wall under `probes/harness/ixprobe --lease gpu`.
