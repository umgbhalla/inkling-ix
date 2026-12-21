# METAL-PERF2-MEMORY — Apple Silicon M4/M4 Max unified memory + Metal 4 memory behavior for LLM inference

Status: **closed** (web/primary-source + local SDK static research only; no GPU/runtime work performed in this pass,
no existing files modified, no commits). Date: 2026-12-22. Owner: research subagent (ix-metal packet).
Companion: `packets/R-METAL-PERF2-MEMORY.md`. Related: `probes/results/METAL-PERF2-WEB.md` (broader PERF2 web survey),
`probes/results/METAL-PERF2.md` / `METAL-UNDOC.md` / `GPU.md` (local `[M]` results), `probes/results/CO-TDP.md` (power/co-tenancy).

Machine context (for all local `[M]` quoted here): Mac16,6 Apple M4 Max 64 GB (MacBook Pro), 40-core GPU, 16-core
CPU (12P+4E), macOS 26.5.2 (25F84), Xcode 26.6, Metal 4, `hw.pagesize` 16 KiB, AC power, `powermode 0` at time of
writing. No new measurements were taken for this document.

## Tags and source tiers
- **[M]** measured on this machine in an earlier local probe (quoted from the repo file named; not re-run here).
- **[S]** verified in a primary source (Apple docs/WWDC/header/feature table) or an explicitly attributed
  third-party report. Third-party measurement numbers are **reported, not reproduced by us**; they stay `[S]`.
  Source tier is noted inline: **(Apple)** primary, **(TP)** third-party measurement/report, **(T3)** community issue.
- **[E]** estimate / inference from cited evidence.
- **[unverified]** not checked on this M4 Max (runtime untested, single-source third-party, or other hardware).

---

## 0. Headline findings (what changes decisions)

1. **`bytesNoCopy`/mmap is a wiring/VM decision, not a page-fault trick.** Wrapping a file-backed mapping makes
   the GPU able to read it with zero copy, but on first GPU use Metal faults/wires the **entire wrapped range**,
   not only touched pages: antirez/ds4 measured an 8 GiB mmap view cost **+8.2–10.3 GiB wired** for only 2 GiB
   touched on M4 Max 128 GB, while 2 MiB `pread` slot buffers wrapped with `bytesNoCopy` cost **≤0.8 GiB wired**
   (reproduced checksums) **[S] (TP)** [ds4#638]. ds4#437 notes "A Metal noCopy MTLBuffer is counted as wired for
   its full length" **[S] (TP)**. Cold GPU reads over file-backed mmap run ~**2.0 GB/s** end-to-end (driver
   fault/wire cost, not GPU throughput): M4-class probe measured 1 GiB cold at 0.537 s wall / 0.005 s GPU, and
   10 cold 3 MiB experts at p50 **16.4 ms** vs **4.95 ms** with `pread` slots (3.3×) **[S] (TP)** [bloomery,
   deltafin]. Conclusion: **prefault or `pread` into bounded slots before dispatch**; never let the GPU demand-
   fault cold weights. Our warm result agrees on parity: mmap 451.4 vs copied shared 445.7 GB/s (+1.3%) `[M]`.
2. **Residency sets are the single largest "mystery latency" lever in 2026 macOS.** macOS 26/27 unwires a
   process's GPU residency ≈**1–2 s** after the last GPU work; a standing `requestResidency()` is not enough.
   llama.cpp added a heartbeat (#17766: every ~500 ms, 180 s default keep-alive); MLX added
   `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS` (#4633); before the fix, MLX idle 12 s dropped wired 8.1→3.2 GiB and
   first compute went 58→342 ms (5.9×) on M4 Pro 64 GB (`[S] (T3)` [mlx#4609]); Ollama measured ~2 s unwire with
   multi-second first request under pressure **[S] (T3)**. Also shard sets: MLX caps each set at 5% of
   `recommendedMaxWorkingSetSize` (default), max 32 sets/queue, because macOS makes residency decisions per set
   (#4211) **[S] (TP)**. On M4 Max our `recommendedMaxWorkingSetSize` = **51.84 GiB** (81% of 64 GiB), `maxBufferLength`
   = **38.88 GiB**, default `iogpu.wired_limit_mb=0` `[M, GPU.md]`.
3. **Over-wiring (or one monolithic queue-wide residency set above the wired headroom) is as bad as unwiring.**
   MoltenVK #2890 (M4 Pro 24 GB, macOS 27.0.1): with one queue-wide `MTLResidencySet` and 11.6 GiB of Metal
   allocations, every submission evicted and re-wired near a **~13.7 GiB** peak wired threshold even with
   `iogpu.wired_limit_mb=18432`; 521k "Wire System Memory" events in 8.9 s, GPU busy 21%, commit→start p50
   **36.8 ms**; fps 2.7 vs 8.7–8.8 with the set disabled (**3.2–3.4× slower**) **[S] (T3)**. oMLX #5996 (M2 Max 32 GB,
   MLX 0.32.5): near the wired threshold, decode fell **~70→12 tok/s** because ~1 GB of 19 sets stayed non-resident
   and each of ~19 command buffers/token spent ~4 ms in `IOGPUCommandQueueSubmitCommandBuffers` **[S] (T3)**.
   Budget **model + KV + scratch + driver overhead below** the wired/residency threshold, or shard/evict explicitly.
4. **Cross-VA aliasing is a coherence trap; one canonical `MTLBuffer` per physical slab.** Apple's Metal 4 rules:
   normal write→read needs `MTL4VisibilityOptionDevice`; `ResourceAlias` is only for multiple VAs backed by the
   same physical addresses (placement-sparse shared tiles, `mach_vm_remap`) **[S] (Apple GPTK skill,
   heaps-views.md / managing-metal4-synchronization)**. Third-party M4 Max testing (MetalWatch) reports AGX GPU
   caches are **not coherent across two `MTLBuffer` VAs aliasing the same pages**: 60–64/64 stale reads across
   `MTLBuffer`/`MTLBarrierScopeBuffers`/fence/CB splits vs 0/64 in a single buffer **[S] (TP, single-source,
   unverified by us)**. Our own PERF2 guidance already says wrap each slab once and pass offsets. **Do not build a
   KV/weights pager by wrapping the same pages twice.**
5. **No public L2/SLC cache controls exist for Metal buffers.** There is no `MTLResource` eviction-priority, L2
   persistence window, or cache-hint API in the SDK headers: only `cpuCacheMode` (Default vs WriteCombined for
   CPU access), storage mode (Shared/Private/Managed/Memoryless), `hazardTrackingMode`, and—textures only—
   `allowGPUOptimizedContents` / `compressionType` **[S] (Apple headers)**. Data implies the SLC (~32–48 MiB on
   this M4 Max `[M, GPU.md]`; 48 MiB per Apple CPU Optimization Guide via jia.je `[S]`; 36 MiB reported by mlx-kda
   for a 32-core M4 Max `[S] (TP)`) is shared with CPU. Residual GPU cache state survives synchronized completion:
   a CPU SLC-selective traversal slows **31% after a 64 MiB GPU footprint and 63% after 512 MiB**, second pass
   recovers **24–38%**; it persists across all storage modes and `optimizeContentsFor*` (M4 Pro) **[S] (TP)**
   [arXiv:2606.27098]. Practical cache levers are layout/streaming discipline and avoiding CPU/GPU co-touch, not hints.
6. **GPU lossless compression is texture-only and not a weight/KV buffer lever.** Metal docs: lossless
   compression applies to GPU-optimized textures, reduces read bandwidth for correlated regions, and is disabled
   for buffer-backed/linear textures, `shaderWrite`, `pixelFormatView`, `unknown`, or block-compressed formats;
   lossy compression additionally forbids `shaderWrite`/`textureBuffer` **[S] (Apple: Optimizing texture data,
   WWDC21 10153/10148)**. Buffers are raw linear memory and have no compression property. For LLM weights (raw
   buffers, high entropy) expect **no gain** `[E]`; a texture-based KV layout would pay format/view constraints
   for unlikely compressibility `[unverified]`—do not pursue until a microbench shows correlated KV wins.
7. **Cold/warm bandwidth ceiling is well understood; the loss is in kernels and residency.** M4 Max spec 546 GB/s
   `[S] (Apple)`; local sustained read **475–523 GB/s**, copy **436–440 GB/s**, SLC knee **32–48 MB** with read peak
   **827 GB/s at 32 MB** `[M, GPU.md]`; independent STREAM-style GPU Triad **478.6 GB/s** (87.6% of spec) `[S] (TP)`
   [reddit]. Yet real decode only moves **~350 GB/s in-kernel for MLX 4-bit** and **~120–150 GB/s for dense
   llama.cpp 27B** on M4 Max/36 GB `[S] (TP)` [john-rocky, llama.cpp#27525]. So for exact-mode decode the gap is
   (a) kernel per-byte efficiency/occupancy and (b) multi-kernel scheduling/residency stalls, not DRAM.
8. **`MTLIOCommandQueue` is a copy/DMA engine, not magic zero-copy: use it as a bounded prefetch ring for cold or
   out-of-core weights.** Local `[M]`: 128 MB batched 16×8 MB `loadBuffer` took **1.69 ms = 79.4 GB/s** vs POSIX
   read+copy **16.46 ms = 8.15 GB/s** (9.74×, warm page cache); compressed `.mtlio` only **0.55–1.16 GiB/s**
   (`METAL-UNDOC.md`). Cold NVMe third-party: 5.96 GB/s internal / 3.31 GB/s USB4 (M3 Max) `[S] (TP)`; M1 Ultra
   internal SSD only +1.6% vs 4-thread `pread` `[S] (TP)`. `loadBuffer` copies into the destination `MTLBuffer`
   (does not share mmap pages), so a ring doubles nothing only if slots are reused; it also consumes DRAM
   bandwidth while compute runs (blit/compute overlap is capped at **1.098×** locally `[M]`).
9. **Metal 4 memory ordering is explicit and coarse-tunable.** MTL4 ignores `hazardTrackingMode`; commands in an
   `MTL4ComputeCommandEncoder` run concurrently unless ordered by intrapass/queue barriers or fences;
   `background`-style overlap is real (independent dispatches ~**7×** faster than barrier-serialized on third-party
   M5 `[S] (TP)`). Visibility options: `None` = execution barrier only (no cache flush), `Device` = flush to GPU
   coherence point (required for cross-encoder write→read), `ResourceAlias` = flush for aliased VAs (slower, only
   for real physical aliases) **[S] (Apple headers/GPTK)**. Local `[M]`: MTL4 pipelined 4-slot ring cuts 8-dispatch
   step **142.1→71.0 µs sync (2.00×)** and ring **82.0→28.4 µs/step (2.89×)**. MTL4 residency is locked at
   command-buffer commit; queue supports ≤32 unique residency sets **[S] (header)**.
10. **Power/turbo state can dominate a memory benchmark.** macOS Low Power vs High Power changes M4 Max decode
    **1.45–3.8×** across models/runtimes `[S] (TP)` [kyu.co]; M4 GPU clock is bimodal on short kernels (Rigel:
    512³ fp16 split 4.65 vs 6.5 TFLOP/s, 145/155 reps) `[S] (TP)`; decode is memory-bound at GPU ~37 W + RAM
    ~15.7 W vs prefill GPU ~58–60 W + RAM ~3.7–5.5 W on M4 Max (llama.cpp#22745) `[S] (TP)`; local all-GPU MMA
    rail 77.5 W, ANE streaming cut GPU read 510→385 GB/s `[M, CO-TDP.md]`. Every probe must record AC/battery,
    `powermode`, warmup, and use interleaved ABAB.

---

## 1. bytesNoCopy / mmap / VM page behavior + MTLIO + IOSurface

### 1.1 What the APIs actually guarantee (primary)
- `newBufferWithBytesNoCopy:length:options:deallocator:` = "Create a buffer by wrapping an existing part of the
  address space" **[S] (MTLDevice.h)**. It allocates no new storage; the pointer must be page-aligned and the
  mapping one contiguous VM region **[S] (Apple docs / MetalWatch [TP])**. Local page size is **16 KiB** `[M,
  REV-01.md: pagesize 16,384]`.
- Shared storage: "This is the default storage mode for `MTLBuffer` instances on integrated GPUs and both
  `MTLBuffer` and `MTLTexture` on Apple silicon GPUs." Coherency is guaranteed at command-buffer boundaries;
  all CPU writes must finish before commit, and CPU reads of GPU writes must wait for GPU completion **[S] (Apple
  docs `storageModeShared`, header)**. `didModifyRange` is only required for `MTLStorageModeManaged`
  **[S] (Apple `didModifyRange` docs)**; on Apple silicon shared is default, managed is legacy/disallowed for
  heaps **[S] (MTLHeap.h disallows managed)**.
- Shared texture (`MTLStorageModeShared`) is coherent at command buffer boundaries, not mid-command-buffer
  **[S] (MTLResource.h comment lines 61–63)**. CPU `replace(region:)` + `optimizeContentsForGPUAccess` is the
  shared-texture fast path; `allowGPUOptimizedContents=false` opts out of compression and gives predictable CPU
  readback **[S] (MTLTexture.h / Optimizing texture data)**.
- `MTL4VisibilityOptionDevice` flush = "Flushes caches to the GPU (device) memory coherence point";
  `ResourceAlias` = "Flushes caches to ensure that aliased virtual addresses are memory consistent" (may be
  system coherence point on some systems) **[S] (MTL4CommandEncoder.h)**. Use `Device` for ordinary dependencies
  and `ResourceAlias` only where multiple VAs alias simultaneously backed pages **[S] (GPTK heaps-views.md)**.

### 1.2 Fault, wiring and eviction behavior (the traps)
- **GPU reads do not demand-fault per 16 KiB page in the way user code assumes.** A file-backed mmap wrapped in
  `bytesNoCopy` is wired by the driver before the command buffer starts; the GPU itself never faults
  **[S] (TP)** [bloomery/metal-offload.md: "the driver faults and wires the whole range before the command buffer
  starts (the GPU itself never faults)"]. Cost on M4-class: 1 GiB cold mmap end-to-end **0.537 s wall = 2.0 GB/s**,
  GPU body only **0.005 s**; second read 0.005 s; 10× 3 MiB cold random experts p50 **16.36 ms** vs **4.95 ms**
  `pread`-slot (3.3×) **[S] (TP)**. ds4#172 on M4 Max 128 GB: real 512-token prefill with cold `bytesNoCopy`
  ran **2.82 tok/s** vs **17.5 tok/s** CPU NEON (6.2× slower); pre-resident phases reached **125 tok/s** at 16k
  **[S] (TP)**. Our 128 MB microbench saw only a 0.71 vs 0.57 ms cold first pass `[M, METAL-PERF2.md]`—too small to
  expose serialized SSD faults; do not extrapolate a small warm file to cold multi-GB weights.
- **Whole-view wiring (the budget bug).** M4 Max 128 GB, macOS 26, 8 GiB mmap view wrapped no-copy: wired grew
  **+10.32 / +8.22 GiB** for a 2 GiB scattered-read workload; 2 MiB aligned `pread` slot buffers:
  **+0.83 / −0.01 GiB** **[S] (TP)** [ds4#638]. A 2 MiB windowed pool view still wires its whole `bytesNoCopy`
  buffer (2.15 GB) per MetalWatch `[S] (TP, unverified)`. MTLIO/`newBufferWithLength` slot buffers can be reused
  and sized to the live working set; the OS can reclaim unused slot buffers if you mark them volatile/empty or
  deallocate them (see §2.5).
- **File-backed vs swap-backed eviction.** Metal shared buffers are swap-backed: eviction requires writing dirty
  pages to swap; file-backed mmap pages are clean and can be dropped/re-read from the original file
  **[S] (TP)** [inference-across-metal README, M5 Air]. This is the real reason mmap is attractive when the model
  exceeds RAM, but only if you manage residency explicitly (slot pool or `pread` + F_NOCACHE) rather than letting
  whole mappings wire. ds4#437: Metal noCopy buffer counted wired for full length; under SSD streaming with
  80 GB cache budget, wired hits 85 GiB with 100 GiB used and no compressor/swapout because file-backed pages
  dominate `[S] (TP)`.
- **Prefault / advise behavior is platform-conflicted.**
  - `posix_madvise(POSIX_MADV_WILLNEED)`/`madvise(MADV_WILLNEED)` was "effectively a no-op on XNU for file pages"
    on an M1 Max study; `F_RDADVISE` in 32 MB chunks lifted cold mmap streaming from 0.66 GB/s to **4.96 GB/s**
    (7.5×), still below 6.6 GB/s `pread` pool with `F_NOCACHE` **[S] (TP)** [deltafin/appleHw.md].
  - A separate M5 Air project reports `MADV_WILLNEED` gave a 2× speedup (16.4→7.5 s forward pass) on a memory-
    constrained 16 GB machine **[S] (TP)** [inference-across-metal README]. **Conflicting third-party reports**;
    treat `MADV_WILLNEED` as best-effort, not a guarantee, and measure on M4 Max. Explicit CPU touch / `pread` is
    deterministic.
  - A per-page one-byte touch walk is an anti-pattern: **1.66 GB/s** vs **13.3 GB/s** bulk `pread` warm-up because
    each 16 KiB page faults individually **[S] (TP)** [EngineTailor recipe]. Use 8 MiB `pread` chunks or
    `F_RDADVISE`.
- **Compressed memory / swap under pressure.** Our own `[M, GPU.md]` touched 56 GiB across 1 GiB buffers
  sequentially with no error but severe pressure: free pages ~4k, swap ~2.2 GiB, wired pages falling as the
  system compressed/evicted. Writes >4 GB fell from **393–410 GB/s** to **230–285 GB/s** at 8–16 GB due to
  "memory-pressure / compressible-page effects" `[M, GPU.md]`. So headline bandwidth numbers require a clean
  memory state (no swap growth, compressor≈0 per ds4#437).
- **`mincore` is the right residency probe.** makepad's `metal_residency_bench` uses `mincore(2)` page-by-page
  to prove whether wrapping a mapping actually made pages resident before GPU use **[S] (TP, source read]**.
  Our recipes below use `mincore` + `phys_footprint` + IORegistry wired, not wall time inference.

### 1.3 Coherence across aliases and IOSurface
- **Canonical slab rule:** one `bytesNoCopy` buffer per physical slab; pass offsets via `buffer.gpuAddress + off`
  (Metal 4 argument tables / GPU addresses) rather than making a second `MTLBuffer` over the same pages. Third-party
  M4 Max test: 60–64/64 stale reads across two VAs even after `MTLBarrierScopeBuffers`/fence/CB split, 0/64 in one
  buffer; root cause claimed to be AGX caches indexed/tagged without physical-address cross-VA invalidation
  **[S] (TP, MetalWatch, single-source/unverified)**. Our policy already matches; probe P3 below confirms on our
  machine.
- **Read-only wrapped pages:** Metal snapshots protection at wrap time; GPU writes to a read-only mapping are
  silently dropped (MetalWatch/ForjaVI, `[S] (TP, unverified)`). Our weights are read-only; any KV/scratch
  buffer must be wrapped `MTLResourceStorageModeShared` with RW mapping.
- **IOSurface:** `newTextureWithDescriptor:iosurface:plane:` shares an IOSurface with Metal **[S] (MTLDevice.h)**;
  IOSurface-backed textures lack the ordinary `MTLBuffer` allocation identity and had to be added explicitly to
  residency sets in the UE fix (missing IOSurface textures made the first fix only partially effective)
  **[S] (T3)** [UE forum]. There is no public "UC" (user-client) shared-mapping API; IOGPU/IOAccelerator user-client
  mappings are private/Apple-only (see `spec/08-apple-private.md`), not usable in exact/mainline metal path. Do not
  probe private UC mappings.

### 1.4 `MTLIOCommandQueue` prefetch rings
Primary behavior **[S] (MTLIOCommandQueue.h, MTLIOCommandBuffer.h, Apple Resource loading, WWDC22 10104)**:
- Default queue is `concurrent`; commands within an IO buffer execute concurrently and IO buffers execute
  concurrently and complete out of order. `maxCommandBufferCount` defaults to **64** (observed in third-party
  `io_probe.m` on M3 Max **[S] (TP)**); `maxCommandsInFlight=0` = system-dependent maximum. `priority` high/normal/low.
- `loadBuffer` reads file bytes into a destination `MTLBuffer` (DMA path; fast). `loadTexture` stages through an
  `MTLIOScratchBuffer` then blits (implement `MTLIOScratchBufferAllocator` to pool scratch and avoid repeated
  allocation). `loadBytes` targets CPU memory. Compressed pack files (`.mtlio`, via `MTLIOCreateCompressionContext`,
  codecs zlib/lzfse/lz4/lzma/lzbitmap) decompress inline and also need scratch. LZ4 = fastest decode; LZFSE = high
  ratio; LZMA = smallest/slowest **[S] (WWDC22 10104)**.
- Synchronize with `MTLSharedEvent`: IO command buffer `signalEvent:value:` after loads, GPU command buffer
  `waitForEvent:value:` before consuming the destination; or signal from GPU when slot is free. `enqueueBarrier` /
  `addBarrier` order within a queue. Logical `enqueue()` before `commit()` fixes cross-thread ordering.
- Bounds: check `status`/`error`; an invalid range past EOF causes error or GPU abort (our PERF2 pitfall: mmap
  past EOF aborted GPU command). Do not load past file size.

Observed numbers:
- Local `[M, METAL-UNDOC.md]`: 128 MB raw file, 16×8 MB `loadBuffer`, concurrent queue, **1.69 ms = 79.4 GB/s**
  vs `Data(contentsOf:)`+memcpy **16.46 ms = 8.15 GB/s** (9.74×, warm page cache, copies into MTLBuffers).
  Compressed `.mtlio`: **0.55–1.16 GiB/s** (out-of-core only). Local cold start previous notes: MTLIO batched
  third-party **23.67 GiB/s** vs POSIX 4.16–7.61 GiB/s `[S] (TP)`; this is warm-page-cache DMA, not SSD rate.
- Cold NVMe: M3 Max internal SSD **437.4 ms I/O / 469.6 ms wall = 5.96 GB/s** with concurrent `.high` MTLIO
  `loadBuffer` vs POSIX `F_NOCACHE` **638.6 ms I/O / 1158.8 ms wall = 4.08 GB/s** (2.47× wall), and 2.32 GB less
  peak heap use (9× lower) **[S] (TP)** [alexpospekhov HARDWARE_LAWS E-045c]. External USB4: 3.31 GB/s MTLIO vs
  3.23 POSIX (1.48× wall). M1 Ultra internal SSD with 4 `pread` threads: 7.418 vs 7.298 GB/s MTLIO (+1.6%),
  external USB equal **[S] (TP)** [joshuaswarren]. So MTLIO wins when avoiding CPU copies/threads matters or cold
  flash is the bottleneck; it does not raise NVMe bandwidth beyond ~6–7 GB/s on this class.
- **Ring recipe:** `K` slots (K=2–4) of layer/expert-sized `MTLBuffer`s, one concurrent high-priority IO queue;
  issue slot `i+1` while compute dispatches on slot `i`; each slot has an `MTLSharedEvent` signaled by the IO
  buffer and waited by the GPU command buffer. Bound queued bytes and `maxCommandBufferCount`; reuse scratch.
  **Bandwidth contention:** IO writes into DRAM concurrently with compute reads; on M4 Max, blit/compute overlap
  only saved **9.8%** (90.6→82.5 ms for 40 MMA + 20×512 MB copies) `[M, METAL-UNDOC.md]`, and ANE DRAM streaming cut
  GPU read 24.6% `[M, CO-TDP]`. Expect prefetch to hide latency, not add free bandwidth. For a fully resident
  model, MTLIO prefetch is useless; use it only for cold start, layer-swapped MoE, or >RAM streaming.
- **Weight load path recommendation:** `newBufferWithLength` (private or shared) + MTLIO batched loads (or
  `pread` into aligned slots) gives predictable wiring bounded by your slot pool; file-backed `bytesNoCopy` is best
  when pages are pre-warmed and the OS file cache can hold the model, with `F_RDADVISE`/`pread` warm-up ahead of
  first use. Avoid `bytesNoCopy` over one huge model mapping when RAM is near the wired limit (whole mapping wires
  on first touch).

---

## 2. Placement heaps, aliasing, sparse, residency sets, purgeable, KV paging, views

### 2.1 `MTLHeap` types and placement
Primary **[S] (MTLHeap.h, GPTK heaps-views.md, Apple MTLHeap docs)**:
- `MTLHeapTypeAutomatic` (default): GPU-optimal layout, Metal picks offsets; best for temporary/write-often.
  `makeAliasable()` only valid for resources from an automatic heap; after making aliasable the old object accesses
  are undefined and must be preceded by GPU completion + fence/event.
- `MTLHeapTypePlacement`: app-specified offsets, for persistent write-rarely data and explicit aliasing; query
  `heapBufferSizeAndAlignWithLength:` / `heapTextureSizeAndAlignWithDescriptor:` per resource. Overlapping
  `[offset, offset+size)` implicitly aliases. Placement is the recommended mode for large persistent weight/table
  heaps. Third-party reports placement alloc/free is ~13.4× cheaper than separate allocations (cited in our
  `METAL-PERF2-WEB.md`; `[S] (TP)`).
- `MTLHeapTypeSparse` is legacy pre-Metal-4 sparse; Metal 4 placement-sparse uses `MTLHeapTypePlacement` with
  `maxCompatiblePlacementSparsePageSize` **[S] (GPTK)**.
- Heap size is rounded up to GPU page granularity; all resources share storage and CPU cache mode; managed and
  memoryless disallowed for heaps **[S] (MTLHeap.h)**.
- **Hazard tracking defaults to untracked for heaps** (header: "For heaps, MTLHazardTrackingModeDefault is treated
  as MTLHazardTrackingModeUntracked"). If you set `Tracked` on a heap, **any modification of any sub-resource
  serializes against reads/writes of all other resources on that heap** ("When a resource on a hazard tracked heap
  is modified, reads and writes from all resources suballocated on that heap will be delayed…") **[S] (MTLHeap.h)**.
  For a weight heap plus tiny per-step KV/scratch buffers this creates false dependencies; use untracked heaps and
  explicit `MTLFence`/`MTLEvent`/MTL4 barriers. MTL4 ignores hazard tracking entirely **[S] (Apple Resource
  synchronization)**.
- Adding a heap to a residency set makes the **entire heap** resident **[S] (GPTK)**. A 40 GB weight heap is fine
  only if you intend to keep 40 GB wired; split heaps by eviction class (resident weights / paged experts /
  transient KV/scratch) and attach different residency sets.
- Placement aliasing ordering: use `MTL4VisibilityOptionDevice` between last use of outgoing resource and first
  use of incoming resource; `ResourceAlias` only if two VAs are simultaneously backed by the same physical pages
  (placement-sparse shared tiles) **[S] (GPTK)**. Never alias a live weight region and an active KV region without
  proving completion; "merely ending an encoder or calling commit() does not mean the GPU is finished"
  **[S] (TP)** [danielcosenza heap lifecycle].

### 2.2 Sparse buffers / textures (Metal 4, macOS 26)
- Device capability queries (compile/static only for now): `supportsPlacementSparse` (macOS 26.4+),
  `MTLDevice.maxBufferLength` `[M, GPU.md = 38.88 GiB]`, `MTLBuffer.sparseBufferTier`
  (None/Tier1, macOS 26), `MTLTexture.sparseTextureTier` (None/Tier1/Tier2) **[S] (MTLDevice.h, MTLResource.h)**.
  Tier1 guarantee: partial backing at sparse page granularity; reading unbacked range **returns zero**, writing
  produces no result; Tier2 adds per-tile activity counters **[S] (MTLResource.h)**. Page sizes **16/64/256 KiB**
  **[S] (MTLSparsePageSize)**.
- Placement-sparse flow **[S] (GPTK heaps-views.md, WWDC25 254, MTL4CommandQueue.h)**:
  create sparse buffer/texture with `placementSparsePageSize` (e.g. `newBufferWithLength:options:placementSparsePageSize:`);
  create placement heap with `maxCompatiblePlacementSparsePageSize >=` resource page size; add **both** the sparse
  resource and backing heap to residency sets; call `MTL4CommandQueue.updateBufferMappings:heap:operations:count:`
  / `updateTextureMappings:` to map/unmap tiles; then **barrier against `MTLStageResourceState`** before consuming.
  Mapping walk order is X,Y,Z / buffer offset order starting at `heapOffset`; you are responsible for the barrier
  and for not accessing a tile after unmap; `heap=nil` only for all-unmap ops. Sharing tiles between a sparse
  texture and sparse buffer gives no meaningful cross-view of data, and copies cannot have source/destination
  aliasing the same tiles. Use `ResourceAlias` only when multiple sparse resources map the same tile and cross a
  barrier.
- **KV-cache view:** sparse is a plausible mechanism for a *gigantic virtual KV address space* with only active
  pages mapped, or for expert cache holes, but on a 64–128 GB M4 Max our KV working sets are GBs and fit in a
  preallocated pool. Risks: per-tile mapping barriers, heap/table fragmentation, whole-heap residency semantics,
  unverified M4 performance, and complexity in the exact path. **Verdict: do not build core KV paging on sparse
  buffers without evidence; preallocate contiguous pools + slot index instead** `[E]`. If explored, gate on
  `supportsPlacementSparse && sparseBufferTier == tier1` and keep only ≤64 MiB mapped in a probe.

### 2.3 Residency sets: limits, behavior, OOM/churn
Primary **[S] (MTLResidencySet.h, Apple "Simplifying GPU resource management with residency sets",
MTL4CommandQueue.h, MTL4CommandBuffer.h)**:
- Up to **32 unique residency sets per command queue** (header comment on `addResidencySet`); same 32 limit
  reported for command buffers/feature tables (MLX PR #4211). Sets contain `MTLAllocation`s (buffers, textures,
  heaps); adding a heap makes all its subresources resident. `addAllocation/removeAllocation` staged then `commit()`;
  `requestResidency()` makes them resident ahead of time; `endResidency()` releases. Metal makes the union of
  all attached sets resident; allocations can be in multiple sets. `MTLResidencySet` does **not** track hazards.
- Residency work normally happens at first command-buffer `commit()` (can stall submission). `requestResidency()`
  moves it earlier; docs note it "may postpone some of the necessary steps … in scenarios where other apps have
  competing memory needs" **[S] (Apple)**. MTL4: `MTL4CommandQueue.addResidencySet`/command-buffer `useResidencySet`
  (MLX comment: Metal locks a command buffer's residency at commit time).
- **Idle unwiring bug / heartbeat:** llama.cpp #17766 (Dec 2025): on macOS Tahoe 26.1 memory became unwired
  ~1 s after model use; attaching sets to the queue was not enough; workaround is a background thread calling
  `requestResidency()` on all sets ~every 500 ms (their loop is 5 ms tick, default keep-alive 3 min,
  `GGML_METAL_RESIDENCY_KEEP_ALIVE_S`) **[S] (T3)**. MLX #4609 (Oct 2026): wired 8.1→3.2 GiB after 12 s idle,
  first compute 58→342 ms; workaround `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=1000`; a maintainer noted "This has
  been recognized as a bug in macOS and will be fixed in future updates" **[S] (T3)** [mlx#4633]. A later M4 Mac
  mini 16 GB report (macOS 26.7) found `iogpu.disable_wired_collector=1` did **not** prevent ~10 GiB unwiring
  during 12 min idle; first request TTFT 9–12 s **[S] (T3)** [mlx#4609 comment]. So heartbeat + avoid assuming
  the sysctl is a fix.
- **Sharding:** MLX `ResidencySets` (resident.h/resident.cpp, PR #4211) puts allocations into multiple sets each
  capped at `MLX_RESIDENCY_SET_MAX_PCT=5%` of `recommendedMaxWorkingSetSize` (min 64 MiB), max 32 sets, all
  attached to every queue. Rationale: "macOS makes residency decisions per residency set, so when a set loses
  residency under GPU memory pressure only the allocations in that set have to be made resident again" **[S] (TP,
  MLX source)**. On M4 Max 64 GB, 5% × 51.84 GiB ≈ **2.6 GiB per set** `[E]`.
- **OOM/churn pathologies:**
  - MoltenVK #2890 (M4 Pro 24 GB): monolithic set above ~13.7 GiB wired → every submit evicts/rewires; 3.4× slower
    fps; `requestResidency` doesn't fix it because over-threshold sets structurally thrash. Also shows
    `recommendedMaxWorkingSetSize` ≠ actual wired ceiling; and raising `iogpu.wired_limit_mb` didn't move the
    effective threshold **[S] (T3)**.
  - MLX #5130 (M5 Max 64 GB): with refresh interval enabled and two ~26 GB models resident (51 GB IOAccelerator),
    a refresh thread held the allocator mutex across `requestResidency()`, which blocks in kernel
    (`IOGPUResourceSetPurgeable`/IOKit trap) paging/compressing memory; process livelocked >4 min, swap-out +79 GiB;
    without refresh it recovered in ~20 s. Fix: never hold allocation locks across `requestResidency`; skip tick
    if previous still running **[S] (T3)**. **Design rule:** asynchronous, non-blocking residency refresh.
  - MLX #3539 (M4 Max 36 GB): LoRA backward at seq 1024 crashed with `kIOGPUCommandBufferCallbackErrorOutOfMemory`
    inside `AGXG16XFamilyResidencySet::_commitAddedAllocations` → `IOGPUResource::commit`; monotonic residency set
    growth from un-recycled slice outputs. Hard Metal OOM is an error callback/abort, not a graceful
    `makeBuffer==nil`, unless you budget yourself **[S] (T3)**.
  - oMLX #5996: if a few MB of a hot decode buffer falls outside the resident subset, every command buffer pays
    submit-time fault overhead (4 ms) even though total footprint is "near" the limit. Keep a **margin** (e.g.
    working set ≤ ~80–85% of effective wired budget; leave 4–8 GB for OS) `[E]`; measure `IOAccelerator In use
    system memory`, `phys_footprint`, `currentAllocatedSize` and swap/compressor, not just your own sum.
  - UE forum (macOS 15+, Apple silicon): resources not named by the current encoder/per-encoder `useResource`
    were evicted by the wired collector mid-game and caused 5–10× slowdowns for 30–120 s; global residency set
    attached to queues + periodic `requestResidency()` fixed it **[S] (T3, TP)**. Note: queue-wide sets help when
    under threshold, hurt when over threshold—the fix is **set size discipline**, not always-on giant set.

### 2.4 KV cache paging / aliasing best practices
- **Preallocate, don't concatenate.** MLX docs "Writing a Fast KV Cache" (M4 Max, 20 bf16 caches [1,4,N,512]):
  append-one-token step at context 512/1024/4096: concatenate **0.90 / 1.11 / 3.73 ms** vs preallocate+update
  **0.24 / 0.21 / 0.22 ms** `[S] (TP, MLX docs)`. Preallocation removes allocator churn (which is also what
  drives residency-set growth and OOM). Our KV plan should allocate fixed `[max_seq]` slabs per layer/visit or a
  single slab with per-layer offsets; use offset math in shaders.
- **One canonical buffer for KV; never alias its VA.** If splitting K/V or per-layer pools, use offsets inside one
  large `MTLBuffer` (or distinct non-aliased heaps) rather than `bytesNoCopy` views over the same pages. If you
  need growable capacity, allocate a power-of-two ring and use a slot index; avoid `MTLHeap` aliasing between live
  KV and scratch.
- **Paged KV (vLLM-style block tables) on Metal** works for concurrency: vLLM-Metal PR #92 reports better TTFT
  and output throughput on M2 Max 36 GB vs mlx-lm, at the cost of worse mean ITL and higher memory (allocates
  `VLLM_METAL_MEMORY_FRACTION`) `[S] (TP, benchmark graphic only)`. For single-stream exact decode, block-table
  indirection adds index reads and fragments contiguous reads; only pay it if serving many sequences or if KV
  must be evictable. Block sizes should be ≥ a few tens of KB to keep TLB/coalescing efficient and aligned to
  16 KiB pages `[E]`.
- **KV quantization is L4/lossy for exact mode** (not memory-only): MLX 4-bit KV is a separate path and TurboQuant/
  TriAttention are lossy `[S] (TP)`; keep exact fp16/bf16 KV for L1/lossless mode unless a measured L4 decision.
  Exact KV footprint = 2 × layers × kv_heads × head_dim × ctx × 2 B; at long context this steals bandwidth from
  weights even when resident, so preallocation + contiguous layout matters for attention kernel efficiency.
- **Reserve KV/activations outside the wired residency set if they are short-lived?** Counterpoint: if KV is read
  every step it must stay resident; putting KV in the same giant set as weights makes one set eviction rewire
  everything. Put KV in its own modest residency set (or in the hot set but keep total below threshold) so an
  eviction event costs one set. Keep transient scratch in a private untracked buffer reused via ring.
- **Purgeable KV:** `setPurgeableState:Volatile` tells OS it may discard contents under pressure (state can become
  `Empty`); before reuse set `NonVolatile` and if return was `Empty`, contents are lost → recompute/reset.
  Header warning: "Any access to the resource by either the CPU or device will be undefined" while purgeable state
  is being changed/volatile **[S] (MTLResource.h lines 302–307)**. Therefore never mark active KV volatile; only
  idle prefix caches/KV blocks that can be recomputed, and hold no in-flight GPU/CPU access while toggling. Apple
  docs: volatile memory is excluded from app memory footprint **[S] (Reducing memory footprint / Xcode docs)**.
  `setPurgeableState` works on `bytesNoCopy` buffers too (deltafin returned nonVolatile; MetalWatch notes
  `MADV_FREE_REUSABLE` caveats) `[S] (TP)`. Heaps can be purgeable; sub-resources inherit heap state and cannot be
  made purgeable individually **[S] (Apple MTLHeap docs)**.
- **Expert/weight paging:** for MoE weights that exceed RAM, `pread`/MTLIO into bounded slots beats whole-mmap
  wiring; evict via residency `removeAllocation`/`endResidency` or reuse slot buffers. On M4 Max 128 GB ds4#437
  showed SSD-streaming at 214–216 tok/s prefill at 8–80 GB budgets; keep slots in a dedicated residency set.

### 2.5 `MTLTextureViewPool` / resource views (Metal 4)
- `MTLTextureViewPool` (macOS/iOS 26) is a preallocated slot pool of lightweight texture/buffer views; each slot
  returns an `MTLResourceID` (single `uint64`; slot N = `baseResourceID + N`), no per-view ObjC allocation;
  `setTextureView:atIndex:`, `setTextureView:descriptor:atIndex:` (format/type/level/slice reinterpretation),
  `setTextureViewFromBuffer:descriptor:offset:bytesPerRow:atIndex:` (typed buffer view); pool descriptor sets
  `resourceViewCount` **[S] (MTLTextureViewPool.h, MTLResourceViewPool.h, GPTK heaps-views.md, WWDC25 254]**.
- Views share parent allocation; writes through view visible through original; binding path: argument table /
  argument buffer expects `MTLResourceID`; render-pass attachments and legacy encoder `setTexture:` need full
  `id<MTLTexture>` views **[S] (GPTK)**. Useful for bindless weight tables, per-layer views, format reinterpretation
  (e.g. fp16 raw buffer viewed as half vectors), or many KV slice views; not needed if kernels already take raw
  buffer GPU addresses. Creating views per decode step is avoidable work: create at setup. No measured M4 LLM
  speedup found `[unverified]`.
- `MTLBuffer` raw access via argument table addresses is simplest for GEMV/attention; view pool is mainly to keep
  argument tables within limits and avoid view object churn.

---

## 3. Bandwidth ceilings, roofline, caches, compression, coherence

### 3.1 Measured ceilings
| Metric | Value | Tag / source |
|---|---|---|
| M4 Max 40c spec bandwidth | 546 GB/s | [S] Apple support specs |
| Local sustained GPU read (≥256 MB, 64–256 threads) | 475–523 GB/s (~87–96% spec) | [M, GPU.md] |
| Local GPU copy (2×bytes/count) | 436–440 GB/s (~218–220 GB/s each way) | [M, GPU.md] |
| Local GPU write (≤4 GB) | 393–410 GB/s; falls 230–285 at 8–16 GB (pressure/compression) | [M, GPU.md] |
| Local SLC knee | read peak 827 GB/s @32 MB, 601 @48 MB, 523 @128 MB; copy peak 904 @20 MB, 525 @32 MB | [M, GPU.md] |
| Independent STREAM-style GPU Copy/Scale/Add/Triad (M4 Max 40c, 0.89 GiB) | 472.2 / 473.1 / 478.7 / 478.6 GB/s | [S] (TP) reddit r/mac |
| CPU Triad (same independent test) | 326.5 GB/s (identical CPU using same DRAM) | [S] (TP) reddit |
| M4 Max SLC from Apple CPU Optimization Guide | 48 MiB, 12-way, 128 B lines; P L2 32 MiB? (per-cluster 16 MiB ×2) | [S] (secondary quote jia.je) |
| M4 Max 32c SLC reported by mlx-kda | 36 MiB (37,748,736 B) | [S] (TP) |
| Shared vs private buffer read (256 MB, local) | 535.0 vs 543.8 GB/s (+1.6%, noise) | [M, METAL-UNDOC.md] |
| MLX 4-bit Qwen3-4B decode in-kernel (M4 Max) | 348–352 GB/s (64–65% of 546) | [S] (TP) john-rocky |
| Dense 27B Q4 llama.cpp effective decode (M4 Max 36 GB) | ~120–150 GB/s vs MLX omlx ~280 GB/s | [S] (TP) llama.cpp#27525 |
| Local 1 GiB read with ANE streaming | GPU 510.4→384.9 GB/s (−24.6%) | [M, CO-TDP.md] |

- **Roofline:** exact decode 10.8 GFLOP/token / 5.5 GB token at 15 TFLOP/s vs 500 GB/s → ~15× bandwidth-bound
  `[M/S, ROOFLINE-BASELINE.md]`. Every byte saved (quantization = L4; smaller KV only lossy) or cached (SLC reuse of
  hot tensors) matters; shaving kernel overhead/occupancy is the remaining exact-mode headroom.
- **SLC vs DRAM:** working sets < ~32 MB can exceed DRAM read rate (827 GB/s local), so per-layer small tensors
  and repeated KV/reference tables may benefit from SLC if not evicted by the weight stream. Weights (5.5 GB
  token) will thrash any SLC; stream them with contiguous, non-overlapping accesses (grid-stride) and avoid
  re-touching weight cache lines. The cold-ring rule: a working set that fits SLC gives misleading "warm" numbers;
  benchmark with ≥3× SLC ring (≥150–192 MiB) `[S] (TP, mlx-kda)`. Residual GPU footprint displaces CPU SLC as
  measured above **[S] (TP)**.
- **No eviction priority API:** Metal has no L2/SLC `accessPolicyWindow`/`persistingL2Cache` equivalent. The only
  cache-behavior knobs are storage/cpu cache mode and texture optimization **[S] (headers)**. `MTLCPUCacheModeWriteCombined`
  is for CPU-written, CPU-never-read data; docs warn reads perform poorly and writes may bypass caches—never use it
  for model weights or KV read by CPU/GPU **[S] (MTLResource.h lines 40–49)]**. For CPU-produced data used once by
  GPU, write-combined shared ring is the intended pattern (avoids cache pollution); for read-mostly weights use
  default cache mode.
- **Coherence cost:** Shared vs Private buffer storage showed only +1.6% `[M]`; on UMA there is no copy to private
  VRAM. "Private" mostly means CPU cannot map it, may give better GPU layout (textures) and enables lossless
  compression for textures; for linear buffers treat as equal performance and choose for access policy.

### 3.2 Compression
- Textures: lossless GPU compression reduces read bandwidth for correlated values (e.g. UI/render targets) and is
  automatic for GPU-optimized private textures with usage `shaderRead`/`renderTarget` and not buffer-backed; call
  `optimizeContentsForGPUAccess` for shared/managed textures after CPU updates; `compressionType = .lossy`
  additionally trades precision/storage but forbids `shaderWrite`, `pixelFormatView`, `textureBuffer`, etc.
  **[S] (MTLTexture.h, Apple Optimizing texture data, WWDC21 10153)**.
- No transparent compression for `MTLBuffer`; LLM weights/KV stored as raw buffers get none `[E]`. Texture-backed
  weights/KV would break linear addressing/coalescing and likely add overhead; not recommended for core engine.
  (Context notes: system memory compression/swap behavior under pressure is separate and hurts bandwidth as seen
  in >4 GB writes `[M]`.)

---

## 4. Scheduling, queues, barriers, power / clock effects

### 4.1 Ordering model and Metal 4
- Legacy `MTLCommandQueue` maintains ordered list of command buffers; queues are thread-safe and multiple queues
  can execute concurrently (use `MTLEvent`/`MTLSharedEvent` to order across queues) **[S] (MTLCommandQueue docs,
  Synchronizing events within a single device)**. A legacy compute encoder's commands execute serially by default
  (can request concurrent dispatch type) **[S] (Resource synchronization)**.
- `MTL4CommandQueue`: commit multiple command buffers as a group; encoding can be parallel across threads (one
  allocator per open command buffer, allocator reset only after GPU completion); order in commit array matters
  for suspend/resume render passes **[S] (MTL4CommandQueue.h, Understanding Metal 4 core API)**. Commands within an
  `MTL4ComputeCommandEncoder` (unified dispatch+blit+AS) run **concurrently** without synchronization **[S] (WWDC25
  254: "Without any additional synchronization, these commands run concurrently")**. The unified encoder removes
  separate blit/encoder boundaries and runs non-overlapping copies concurrently; overlapping copies run sequentially
  **[S] (Apple Combining blit and compute sample)**.
- Synchronization vocabulary:
  - intrapass / encoder barrier (`barrierAfterEncoderStages:beforeEncoderStages:`): within one encoder/pass.
  - producer queue barrier (`barrierAfterStages:beforeQueueStages:`): blocks named stages in later passes on same
    queue; consumer queue barrier (`barrierAfterQueueStages:beforeStages:`): waits for prior passes before named
    stages in this pass. Barriers filter by `MTLStages` (dispatch/blit/resourceState/render stages).
  - fences (`updateFence`/`waitForFence`): cross-encoder within queue? Apple lists fences per-pass across command
    queue; third-party found fences inside one MTL4 compute encoder do **not** order dispatches (must use encoder
    barrier) `[S] (TP, scratchy/PERF2-WEB)`.
  - events (`MTLEvent`) across queues on same device; `MTLSharedEvent` across CPU/device/other devices. Largest
    scope.
  - `MTL4VisibilityOptionNone`: execution-only, no cache flush. `Device`: flush to GPU coherence point (required
    when a later command reads data written by an earlier pass/encoder). `ResourceAlias`: also handles aliased VAs.
    Apple: independent no-barrier dispatches overlap up to ~7× on M5 third-party; M5 decode with `None` was
    10–12% faster than `Device` but is only safe when no data dependency; for dependent decode chain use `Device`
    or prove bit-exact over long runs (we must keep exact mode safe) **[S] (Apple GPTK, T3 scratchy, PERF2-WEB)**.
- **Memory ordering vs residency:** MTL4 resources require residency sets (no implicit encoder resource
  declarations like legacy `useResource`); attach sets at queue or command buffer, remember commit-time lock;
  MTL4 ignores hazard tracking; `addResidencySet` ≤32 **[S] (headers)**.
- **Parallel encode/launch:** MTL4 4-slot ring local `[M, METAL-PERF2.md]`: sync 8-dispatch step 142.1→71.0 µs
  (2.00×); ring 4 in flight 82.0→28.4 µs/step (2.89×). Commit cost drops; without barriers GPU may overlap
  independent work, but dependent decode must be serialized at encoder/queue barrier granularity. Minimal stage
  masks (e.g. blit→dispatch) let unrelated stages overlap. Beware `MTL4Compiler` concurrency bug on macOS 26.5
  (one compiler per device) `[S] (T3, PERF2-WEB)`.

### 4.2 Overlapping I/O and compute
- Local `[M, METAL-UNDOC.md]`: 40 MMA dispatches (~100 ms) sequential with 20×512 MB blit copies = **90.6 ms**;
  concurrent on two queues **82.5 ms** (1.098×). Bandwidth-bound: both compete for the same memory bus.
- Local `[M]`: GPU read 510.4 GB/s alone; with ANE streaming DRAM weights, GPU read **384.9 GB/s (−24.6%)**
  while ANE compute stays flat `[CO-TDP.md]`. Same physics for MTLIO prefetch/CPU reads: overlapping consumes
  bandwidth; overlap only pays when one side is latency/compute-bound (e.g., compute prefill kernel using <feeds
  bandwidth, or SSD load feeding a stalled GPU).
- `MTLIOScratchBufferAllocator` avoids system allocation per texture/decompress load; pool scratch buffers with
  reuse after IO command completion. Bounded queues (`maxCommandBufferCount`, `maxCommandsInFlight`, application
  byte budget) prevent memory spikes **[S] (headers, danielcosenza streaming lifecycle)**. Use a high-priority
  IO queue for next-layer/page-in needed soon (e.g., router-selected experts) and normal/low for background
  prefault; but only one high-priority queue needed; creating many IO queues creates worker threads/overhead
  **[S] (TP, Zhihu analysis of `maxCommandsInFlight` implementation; treat implementation detail as unverified)**.
- CPU/GPU contention: a high-priority CPU stream slowed GPU 16% (paired median, M4 Pro); background QoS was
  indistinguishable from baseline **[S] (TP)** [arXiv:2606.27098]. So pin any CPU weight prep/loader threads to
  background/E-cores or keep them off the GPU lease window.

### 4.3 Power, clocks, modes
- Local `[M, CO-TDP.md]`: GPU MMA 15.6 TFLOP/s draws ~77.5 W GPU rail; ANE ~2 W for 9.5–13.7 TFLOP/s; all-three
  ~95 W rails in 10 s burst; sustained 30 s GPU-only held 15.56 TFLOP/s. DRAM rail idle ~0.29 W; memory stream
  cost not separately metered at high throughput in that run (all-three DRAM 1.39 W only because GPU MMA is
  compute-bound and ANE weights small) `[M]`.
- M4 Max power profile (third-party): decode (bandwidth-bound) GPU ~**37 W**, RAM power jumps 4→**15.7 W**;
  prefill (compute-bound) GPU ~**58–60 W**, RAM **3.7–5.5 W**; system ~109 W decode vs 145–152 W prefill
  `[S] (TP, llama.cpp#22745)`.
- Power modes: `powermode 1` (Low Power) vs `powermode 2` (High Power) on M4 Max 128 GB changed decode
  **1.45–3.8×** (e.g., MoE 35B-A3B 4-bit 53.7→78.1 tok/s = 1.45×; dense 27B 11.1→22.3 = 2.0×; NVFP4 51.9→107.1 =
  2.06×; ds4 q2 8.9→27.0 = 3.03×) in single-run tests `[S] (TP, kyu.co)`. Background: Low Power caps GPU/CPU
  clocks; mlx-kda warns "GPU clocks and DRAM bandwidth are capped" and refuses promotion when low power/battery
  detected **[S] (TP)**. Current local state at research time: AC, `powermode 0` (normal/automatic) `[M]`.
- GPU clock-state bimodality: short kernels can land in low P-state; Rigel 512³ fp16 MPP runs split 4.65 vs 6.5
  TFLOP/s (145 vs 155 of 300 reps), 1024³ 12.7 with rare 6.4 tail, 2048³ stable 14.8 `[S] (TP)`. Decode profile
  on M4 Max (LiteRT/MLX) showed GPU at top **1578 MHz** in every cell while powermetrics idle baseline 666 MHz;
  int4 build drew 20.2 W vs q8 17.4 W for same ~147–148 mJ/token despite 39% fewer bytes (dequant/ALU bound)
  `[S] (TP) john-rocky`. Implication: memory-bound GEMV may not draw max power; short probe kernels under-report
  due to clock ramp; always warm and use ≥20–50 ms of GPU work or interleave baseline/variant in same process.
- Thermal/AC: laptop ~90–100 W adapter; never run sustained full load. For probes, keep total wall <10–20 s and
  GPU work <5 s per arm; record `pmset -g therm`, AC state, `powermode`, and co-tenant load (no other GPU jobs).
- HBM/LPDDR clock/thermal throttling: no public per-rail frequency telemetry without `powermetrics` sudo on this
  setup; IOReport `Energy Model` and `GPU Stats` (`GPUPH`/interrupt stats) are root-free `[M, CO-TDP.md]`.
  Memory-bound throughput can be checked for drift by repeating baseline A inside ABAB pairs.

---

## 5. Concrete probe recipes (safe, short, ranked)

**Common safety contract** for every probe below:
- Build with `xcrun swiftc -O -framework Metal -framework Foundation <src.swift> -o <bin>` offline; no Metal
  compiler concurrency; no private IOGPU/AGX/ANE calls; no `sudo`, no `sysctl` writes, no `pmset` changes.
- Run only via `probes/harness/ixprobe <id> --timeout 20 --repeat 3 --lease gpu -- <bin>` (one GPU lease, idle
  gate, scratch auto-delete, trace). If another agent is building, do not disable gates; wait. Keep one job at a
  time; verify lease free and scratch clean after.
- Memory cap per probe: ≤ **1.5 GiB total** allocations/GPU buffers (≤ 3% of 64 GiB), no multi-GiB concurrent
  live sets; never fill RAM, never trigger compressor/swap; check `vm_stat`/`phys_footprint` before/after.
  Free all buffers and wait for command-buffer completion before exit.
- All descriptors validated: buffer sizes/offsets/alignments in-range; no sparse/unbacked reads unless explicitly
  supported query passed; no writes to RO mappings; no reading mapped output before completion; no GPU page
  faults (keep buffers CPU-prefaulted before first GPU use).
- Interleave arms in the same process (ABAB, ≥5 reps after warmup); report median + spread; record
  `powermode`/AC/display state and device `recommendedMaxWorkingSetSize`/`currentAllocatedSize`; use GPU
  start/end timestamps (MTL4CounterHeap or `GPUStartTime`/`GPUEndTime`) plus wall.
- Do not use `iogpu.disable_wired_collector` or wired-limit changes; measure within default environment.
- Any probe that could stress macOS wired collector must stay far below `recommendedMaxWorkingSetSize` (≤10 GiB
  here, ideally ≤1.5 GiB) and never allocate concurrently with an existing model process.

Ranked list (impact on decode bandwidth > prefill > weight load, weighted by safety):

| # | Probe (new file under `probes/metal-undoc/`) | What it measures | Expected impact | Risk | Arms / acceptance |
|---|---|---|---|---|---|
| **1** | `memp_residency_idle.swift` | Residency drop + first-work latency vs idle; heartbeat + sharding | **High (decode latency after idle, multi-s)** | Low | 512 MiB–1 GiB buffer, 4 sharded sets (≤32) vs 1 set; measure GPU work p50/p99 immediately, after idle 0/2/5/10 s, with/without background `requestResidency` (100 ms–1 s tick). Read `phys_footprint`, `currentAllocatedSize`, IORegistry wired. Acceptance: tick prevents first-work latency blowup; no mutex hold across requestResidency; never exceed 1.5 GiB. Compare to llama.cpp/MLX behavior. |
| **2** | `memp_wire_accounting.swift` | Whole-range wiring of `bytesNoCopy`; `mincore`/wired deltas; anonymous vs file-backed | **High (memory budget & cold weights + OOM avoidance)** | Low–Med | Create 512 MiB–1 GiB scratch file (write with `F_NOCACHE`), mmap `MAP_SHARED|PROT_READ`, wrap `newBufferWithBytesNoCopy`; read 32 MiB scattered on GPU; sample `mincore` of full mapping, `phys_footprint`, IORegistry wired before/after; arms: wrap-only (no GPU), GPU read 32 MiB, full warm; compare aligned 2 MiB `pread` slot buffers wrapped no-copy; check `munmap` after buffer release. Acceptance: confirms whether whole mapping wires on first GPU touch on M4 Max and whether slot buffers stay proportional. |
| **3** | `memp_cold_load_paths.swift` | Cold weight load: POSIX `pread`+copy vs `pread` slot + noCopy vs mmap noCopy + `F_RDADVISE`/`MADV_WILLNEED` vs MTLIO batched | **High (cold start / prefill first-token)** | Low–Med | 512 MiB scratch file, `F_NOCACHE`; arms in randomized order across fresh dispatch sizes or recreated file (avoid exhausting page cache; keep sweep small). Measure wall, GPU-busy time after load, wired delta, CPU time; check checksums. Acceptance: rank load paths; confirm whether GPU-side no-copy ever touches pages without CPU prefault; measure load/compute overlap separately. |
| **4** | `memp_l4_vis_ab.swift` | MTL4 `None` vs `Device` vs `ResourceAlias` correctness + cost; heap alias coherence | **High (decode safety/perf for dependent chains)** | Low | Two dependent dispatches across encoders writing/reading buffer; 2000 repetitions, bitwise compare `None` vs `Device` (and `ResourceAlias`) vs legacy fence; measure GPU us and host step. Also two placement-heap MTLBuffers at same offset: write A, barrier Device, read B (checksum); compare `ResourceAlias`; also tracked-heap serialization on disjoint buffers vs untracked. Acceptance: only keep `None` if bitwise deterministic across ≥10^5 runs; quantify barrier overhead on M4. |
| **5** | `memp_alias_coherence.swift` | Replicate cross-VA `MTLBuffer` aliasing coherence claim | **High (design law: never double-wrap slab)** | Low | 64 MiB anon mmap wrapped twice (`bufA`, `bufB` at same VA range, shared mode RW); GPU writes pattern via bufA + `Device` barrier (or completion) then reads via bufB, checksum vs read via bufA; variants: same-buffer control, CB split, `MTL4VisibilityOptionResourceAlias`. Acceptance: determine if M4 Max is coherent across VAs; if stale reads confirmed, canonical-slab rule is mandatory. |
| **6** | `memp_mtlio_ring.swift` | MTLIO prefetch ring overlap with compute; queue depth/slots; memory footprint | **Medium (cold / out-of-core prefill)** | Low | 512 MB–1 GiB file; 4–8 chunks of 32–64 MiB; MTLIO concurrent queue (maxCommandsInFlight 2/4/8), ring K=1/2/4 slots; compute kernel reads 512 MiB resident weights while loading next slot; arms: compute-only, IO-only, sequential, overlapped; measure GPU-busy/total wall, slot wait, checksum. Use dedicated MTLIOScratchBufferAllocator test for `loadTexture` on a small 64×64 texture. Acceptance: overlap hides load only when compute is not saturating DRAM; quantify contention. |
| **7** | `memp_slc_ring_roofline.swift` | SLC knee + cold-ring rule on this M4 Max; residual CPU cache state | **Medium (cost model / avoid warm-cache lies)** | Low | Reuse local `bw2` kernel across working sets 4–512 MiB; ring of ≥4 distinct buffers ≥192 MiB for cold; measure read/copy; time a 16 MiB CPU SLC-selective traversal before and after a 64/512 MiB GPU sweep (same process, synchronized completion) to reproduce 31–63% penalty on M4 Max. Acceptance: document SLC size knee and cold-vs-warm multipliers; all SLC probes must state working-set vs SLC. |
| **8** | `memp_power_clock.swift` | Memory-bound GEMV vs compute-bound MMA rails/clocks at fixed work; mode/state hygiene | **Medium (choosing probe conditions, energy model)** | Low | Short 2–3 s kernels: (a) 512 MiB stream read / small GEMV, (b) 2048³ fp16 MMA; repeat 3× interleaved; read IOReport `Energy Model` GPU/DRAM/SoC rails and GPU active/residency via existing `probes/prv/ioreport_energy.c` helpers (no sudo); record `powermode`, AC, thermal, and GPU timestamps; no switching power modes (would be a system change without approval). Acceptance: rail/clock profiles; measures warmup requirement (discard first reps). |
| **9** | `memp_purgeable_kv.swift` | Purgeable states on shared no-copy and heap buffers; volatile→empty recovery; CPU/GPU access ordering | **Low–Medium (idle KV cache memory reclaim)** | Low–Med | 64 MiB shared buffer; mark Volatile only when no work in flight; allocate a competing 256 MiB buffer to encourage but not force purge; set NonVolatile and check returned state; if Empty recompute data; never access while volatile. Also test heap-level `setPurgeableState`. Acceptance: confirm state transitions/flags (returned previous/current state) and data loss behavior; no OOM induction. |
| **10** | `memp_textureviewpool_kv.swift` | `MTLTextureViewPool` slot creation/update cost vs full texture views; buffer-backed typed views | **Low (bindless plumbing, not bandwidth)** | Low | 128 MiB KV-like buffer; view pool with 256/1024 slots; create half/float4 views via `setTextureViewFromBuffer`; rebind per simulated step vs prebuilt; measure encode/host overhead and a simple read kernel; correctness check. Query `supportsPlacementSparse`/`sparseBufferTier`/`sparseTextureTier` (read-only) in same run, no sparse allocation yet. Acceptance: report whether view pool beats direct buffer addresses; only pursue if host/encode overhead is measurable. |
| **11** | `memp_sparse_pages.swift` | Placement-sparse buffer mapping/unmapping cost and barrier semantics (only if queries report Tier1 + placement support) | **Low for resident KV; potential for >RAM paging** | Med (new API, complexity) | Gate on `supportsPlacementSparse == true && sparseBufferTier == .tier1`; create 64 MiB placement heap + sparse buffer with 64 KiB pages; map 8 tiles, write via compute, `barrier` `MTLStageResourceState`, read back; check unbacked read returns 0; unmap + barrier; measure map/unmap latency. Keep heap in residency set. Abort cleanly if unsupported. Acceptance: confirm M4 Max support/behavior and per-map cost; do not use for core KV unless clearly better than preallocated pool. |
| **12** | `memp_shared_coherence.swift` | CPU↔GPU shared/no-copy visibility at command boundary; write-combined vs default; `didModifyRange` non-issue | **Low (correctness hygiene)** | Low | CPU writes pattern into shared buffer before commit, GPU reads/checks; GPU writes, completion wait, CPU reads/checks; repeat with `MTLCPUCacheModeWriteCombined` (writes only, CPU never reads) to observe perf; verify no `didModifyRange` needed on Apple silicon shared. Do not write via CPU while GPU command in flight (data race). Acceptance: validate coherence contract; quantify write-combined only if relevant. |

**Expected highest-value probes for Inkling:** #1 (idle residency/heartbeat) and #2–#3 (wiring/cold-load path) directly
address observed multi-second/MB-scale failures; #4–#5 lock down correctness rules for MTL4 barriers and aliasing;
#6/#7 refine cold/streaming design; #8 informs measurement hygiene; #9–#12 are opportunistic.

Harness notes: `ixprobe` args as in `probes/harness/README.md` (`--repeat`, `--timeout`, `--lease gpu`); compile
outside lease with `taskpolicy -b nice -n 19 xcrun swiftc -O ...`; run binary under lease; `probes/results/clean/<id>/run-*`
auto-saved; clean scratch. Do not commit binaries. Existing probe sources to reuse helpers/patterns:
`probes/bw.swift`, `bw2.swift`, `probes/wired3.swift`, `probes/device.swift`, `probes/metal-undoc/mmap_probe.swift`,
`io_probe.swift`, `storage_probe.swift`, `overlap_probe.swift`, `queue_probe.swift`, `ring_probe.swift`.

---

## 6. Source ledger

**Primary (Apple, local headers/docs; fetched 2026-12-22):**
- Local SDK headers (Xcode 26.6): `MTLHeap.h`, `MTLResidencySet.h`, `MTLIOCommandQueue.h`, `MTLIOCommandBuffer.h`,
  `MTLResource.h`, `MTLBuffer.h`, `MTLTexture.h`, `MTLTextureViewPool.h`, `MTLResourceViewPool.h`,
  `MTL4CommandEncoder.h`, `MTL4CommandQueue.h`, `MTL4CommandBuffer.h`, `MTLDevice.h` (quotes in text).
- Apple: "Simplifying GPU resource management with residency sets" —
  https://developer.apple.com/documentation/metal/simplifying-gpu-resource-management-with-residency-sets
- Apple: `MTLResidencySet` / `requestResidency()` — https://developer.apple.com/documentation/metal/mtlresidencyset ,
  https://developer.apple.com/documentation/metal/mtlresidencyset/requestresidency()
- Apple: "Resource loading", `MTLIOCommandQueue`, `MTLIOCommandQueueDescriptor` —
  https://developer.apple.com/documentation/metal/resource-loading ,
  https://developer.apple.com/documentation/metal/mtliocommandqueue ,
  https://developer.apple.com/documentation/metal/mtliocommandqueuedescriptor
- Apple WWDC22 10104 "Load resources faster with Metal 3" — https://developer.apple.com/videos/play/wwdc2022/10104
- Apple: "Setting resource storage modes", "Choosing a resource storage mode for Apple GPUs",
  "Synchronizing CPU and GPU work", "Optimizing texture data", `didModifyRange` —
  https://developer.apple.com/documentation/metal/setting-resource-storage-modes ,
  https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus ,
  https://developer.apple.com/documentation/metal/optimizing-texture-data ,
  https://developer.apple.com/documentation/metal/mtlbuffer/didmodifyrange(_:)
- Apple: "Resource synchronization", "Synchronizing passes with producer barriers", "Consumer barriers",
  "Understanding the Metal 4 core API", `MTLStages`, `MTLCommandQueue` —
  https://developer.apple.com/documentation/metal/resource-synchronization ,
  https://developer.apple.com/documentation/metal/synchronizing-passes-with-producer-barriers ,
  https://developer.apple.com/documentation/metal/synchronizing-passes-with-consumer-barriers ,
  https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api ,
  https://developer.apple.com/documentation/metal/synchronizing-events-within-a-single-device
- Apple WWDC25 254 "Explore Metal 4 games" — https://developer.apple.com/videos/play/wwdc2025/254 (unified compute,
  residency, placement sparse, visibility, TextureViewPool at 15:00–17:30)
- Apple: "Combining blit and compute operations in a single pass" —
  https://developer.apple.com/documentation/metal/combining-blit-and-compute-operations-in-a-single-pass
- Apple GPTK skills (primary Apple repo): `managing-metal4-resources/references/heaps-views.md` and
  `managing-metal4-synchronization.md` —
  https://github.com/apple/game-porting-toolkit/blob/main/game-porting-skills/skills/managing-metal4-resources/references/heaps-views.md
- Apple: "Reducing the memory footprint of Metal apps", `MTLHazardTrackingMode` —
  https://developer.apple.com/documentation/metal/reducing-the-memory-footprint-of-metal-apps ,
  https://developer.apple.com/documentation/metal/mtlhazardtrackingmode
- Apple Tech Talks 10580 "Metal Compute on MacBook Pro" (lossless texture compression, UMA, shared) —
  https://developer.apple.com/videos/play/tech-talks/10580
- Apple WWDC21 10153 / 10148 (lossless compression constraints) —
  https://developer.apple.com/videos/play/wwdc2021/10153/ , https://developer.apple.com/videos/play/wwdc2021/10148
- Apple Support M4 Max specs: https://support.apple.com/en-us/121553 , https://support.apple.com/en-us/122211

**Local measured (quoted `[M]`, not re-run in this pass):**
- `probes/results/GPU.md` (bandwidth curve, SLC knee, device limits, wired behavior)
- `probes/results/METAL-UNDOC.md` (MTLIO batched load, shared vs private, blit/compute overlap)
- `probes/results/METAL-PERF2.md` (mmap warm/cold microbench, MTL4 ring)
- `probes/results/CO-TDP.md` (rails, ANE contention, thermal/AC state)
- `probes/results/ROOFLINE-BASELINE.md` (decode/prefill roofline)
- `probes/results/REV-01.md` (page size 16 KiB, L2 sizes, hardware state)

**Third-party / community (all reported numbers `[S] (TP/T3)`, not reproduced):**
- antirez/ds4 #172 (cold bytesNoCopy prefill 2.82 vs 17.5 t/s; staging) —
  https://github.com/antirez/ds4/issues/172
- antirez/ds4 #437 (noCopy counted wired full length; SSD streaming budgets) —
  https://github.com/antirez/ds4/issues/437
- antirez/ds4 #638 (8 GiB mmap view wires 8–10 GiB; 2 MiB pread slots ≤0.8 GiB; M4 Max 128 GB) —
  https://github.com/antirez/ds4/issues/638
- bloomery `docs/research/metal-offload.md` (cold GPU fault 2.0 GB/s; whole-range wire before CB; 3.3×) —
  https://github.com/midagedev/bloomery/blob/main/docs/research/metal-offload.md
- deltafin `research/study/appleHw.md` (MADV_WILLNEED no-op; F_RDADVISE; mmap wrapping checks) —
  https://github.com/gavamedia/deltafin/blob/905d8ed145776a75e08344094dc5ed819dca775f/research/study/appleHw.md
- MidasMulli `inference-across-metal` (M5 Air: MADV_WILLNEED 2×; swap-backed vs file-backed) —
  https://github.com/MidasMulli/inference-across-metal
- EngineTailor recipe (per-page touch 1.66 vs 13.3 GB/s pread) —
  https://github.com/qhy991/EngineTailor/blob/main/recipes/mapped-prepared-weights-first-touch-in-consumer.md
- makepad `metal_residency_bench` (mincore residency probe) —
  https://github.com/makepad/makepad/blob/main/libs/ai/metal/src/bin/metal_residency_bench.rs
- MLX residency: `resident.h`/`resident.cpp`, PR #4211 (5% cap, 32 sets), #4609 (idle unwire, 58→342 ms),
  #4633 (refresh env, maintainer macOS bug note), #5130 (mutex livelock), #3539 (residency OOM) —
  https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/resident.h ,
  https://github.com/ml-explore/mlx/pull/4211 , https://github.com/ml-explore/mlx/issues/4609 ,
  https://github.com/ml-explore/mlx/pull/4633 , https://github.com/ml-explore/mlx/issues/5130 ,
  https://github.com/ml-explore/mlx/issues/3539
- llama.cpp #17766 (heartbeat 500 ms, 3 min keep-alive) —
  https://github.com/ggml-org/llama.cpp/pull/17766 ; llama.cpp #25937 (endResidency unwired bug) —
  https://github.com/ggml-org/llama.cpp/issues/25937
- MoltenVK #2890 (monolithic residency set over ~13.7 GiB, 3.4× slower, M4 Pro 24 GB) —
  https://github.com/KhronosGroup/MoltenVK/issues/2890
- oMLX #5996 (decode 70→12 tok/s near wired threshold, M2 Max 32 GB) —
  https://github.com/jundot/omlx/issues/5996
- UE forum residency eviction (5–10× slowdowns; global set fix; IOSurface textures) —
  https://forums.unrealengine.com/t/mac-metal-gpu-memory-taken-out-of-residency-mid-game-every-pass-slows-5-10x-for-30-120-s-per-encoder-residency-metalcommandencoder-residency-caching-broken/2874692
- Ollama #18744 (idle unwire MLX) — https://github.com/ollama/ollama/issues/18744
- MetalWatch UMA guide (cross-VA AGX cache incoherence; RO wrap drops; windowed pools; macOS 26 wired panic note) —
  https://metalwatch-vi.github.io/playbook/guides/mach-vm-uma (single-source/uncorroborated; treat as `[unverified]`)
- Daniel Cosenza heap aliasing/lifecycle and MTLIO streaming notes —
  https://danielcosenza.com/posts/mac-metal-heap-aliasing-lifecycle ,
  https://danielcosenza.com/posts/mac-metal-io-asset-streaming-lifecycle/
- arXiv:2606.27098 "Residual GPU Cache State on Apple M4 Pro" —
  https://arxiv.org/abs/2606.27098 (31%/63% CPU penalty, 16% GPU under high-priority CPU, storage modes don't scrub)
- MLX docs "Writing a Fast KV Cache" (M4 Max preallocate 0.22–0.24 ms vs concat 0.90–3.73 ms) —
  https://ml-explore.github.io/mlx/build/html/usage/kv_cache.html
- vLLM-Metal PR #92 paged KV cache (M2 Max 36 GB benchmark) —
  https://github.com/vllm-project/vllm-metal/pull/92
- kyu.co M4 Max 128 GB Low vs High Power decode benchmark —
  https://kyu.co/posts/local-llm-m4-max-benchmark-2026-05-10
- llama.cpp #22745 (M4 Max decode/prefill GPU vs RAM power) —
  https://github.com/ggml-org/llama.cpp/issues/22745
- Rigel, arXiv:2606.12765 (M4 Max clock bimodality, power, cache-resident fusion) —
  https://arxiv.org/html/2606.12765
- john-rocky apple-silicon-llm-bench metal profile M4 Max (in-kernel GB/s, 1578 MHz, energy/token) —
  https://github.com/john-rocky/apple-silicon-llm-bench/blob/main/docs/metal-profile-m4max.md
- llama.cpp #27525 (dense 27B M4 Max 36 GB 120–150 vs MLX 280 GB/s) —
  https://github.com/ggml-org/llama.cpp/issues/27525
- Reddit r/mac STREAM M4 Max (GPU Triad 478.6 GB/s) —
  https://www.reddit.com/r/mac/comments/1rnd8er/mac_memory_bandwidth_benchmark_results
- jia.je Apple M4 microarchitecture notes (Apple CPU Optimization Guide: M4 Max SLC 48 MiB) —
  https://jia.je/hardware/2025/05/21/apple-m4
- mlx-kda (36 MiB SLC, cold-ring methodology, low-power warnings) —
  https://github.com/rachittshah/mlx-kda
- alexpospekhov HARDWARE_LAWS E-045c (MTLIO cold NVMe DMA) —
  https://github.com/alexpospekhov/inkling-2-mini-apple-silicon/blob/main/docs/APPLE_SILICON_26_HARDWARE_LAWS.md
- joshuaswarren MFlashKV on Apple Silicon (M1 Ultra MTLIO vs 4-thread pread) —
  https://joshuaswarren.com/blog/mflashkv-on-apple-silicon/
- qhy991/EngineTailor, MidasMulli, etc. listed above.

## 7. Open questions / what still needs `[M]`
- Does M4 Max wire a whole `bytesNoCopy` range before GPU start (like M4 Pro/M3) or lazily? Our 128 MB microbench
  can't distinguish; probe #2 must measure with `mincore`/wired counters at 1 GiB.
- Does `MADV_WILLNEED` do anything for file-backed mappings on M4 Max/macOS 26.5.2? Conflicting TP reports; probe #3.
- Actual effective wired ceiling with sharded residency sets and default `wired_limit_mb=0` on M4 Max 64 GB
  (recommendedMaxWorkingSetSize 51.84 GiB; what happens at 40/48/52 GiB simultaneous vs sequential); avoid
  inducing OOM/swap—only safe small-scale shard tests first.
- Whether MTL4 `VisibilityOptionNone` is deterministic for our exact decode chain on M4 Max (probe #4), and
  whether `MTL4VisibilityOptionResourceAlias` on aliased VAs costs more than `Device` (probe #4; don't use on hot
  path unless needed).
- Cross-VA aliasing incoherence on this M4 Max (probe #5) and RO-wrap write drop.
- Whether `MTLTextureViewPool` gives any host/GPU savings vs direct GPU addresses for KV/layer binding on M4 Max.
- Sparse placement buffer support/performance on M4 Max (probe #11 gate); likely not worth core KV.
