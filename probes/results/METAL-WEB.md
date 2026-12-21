# GAP-METAL-WEB — Metal 4 / Apple Silicon GPU features for LLM inference (web + primary-source survey)

Status: **closed** (research only). No GPU/Metal execution, no benchmarks, no commits, no existing file edits.
Date: 2026-12-22.

Machine/toolchain context (for interpreting availability): Mac16,6 Apple M4 Max (40 GPU cores, Apple9),
macOS 26.5.2 (25F84), Xcode 26.6, `xcrun metal` 32023.883, default MSL 4.0 (`__METAL_VERSION__ == 400`).
Headers read from `$(xcrun --show-sdk-path)/System/Library/Frameworks/Metal.framework/Headers` and the Metal
toolchain include directory. The only local "execution" done here was a tiny **offline** `xcrun metal -c`
compile (CPU-only) to check MSL types/availability; it was not run on the GPU.

Tag legend:
- **[S]** verified in a primary source (Apple docs/WWDC/spec/SDK header) or an explicitly attributed third-party report.
  Third-party measured numbers are **not** independently reproduced here; they stay `[S]` with the reporter named.
- **[M]** measured on this machine by our own harness. No new `[M]` numbers in this packet; existing ones from
  `probes/results/GPU.md` are quoted as `[M]` from there.
- **[E]** estimate.
- **[unverified]** not verified on this M4 Max (runtime untested, compile-only, or claimed by one secondary source).

---

## 0. Headline findings

1. **`bfloat` exists in MSL; `bfloat16`/`bfloat16_t` are the wrong names.** A local offline compile
   (`xcrun metal -std=metal4.0 -c`, rc=0, no GPU run) accepted `bfloat`, `simdgroup_bfloat8x8`,
   `simdgroup_multiply_accumulate` on bfloat fragments, an MPP `matmul2d` with `bfloat` operands, and an MPP
   `matmul2d` with `int4b_format` as the right operand. `[S]` (local compile). MSL 4.1 spec §2.4 lists
   `simdgroup_bfloat8x8` (Metal 3.1+) and §7.2.1 lists bfloat MPP rows (Metal 4 + OS 26.1); the feature-set tables
   list `MTLDataType.bfloat` for Metal 3 & 4, Apple6+. **The earlier GPU-03 conclusion ("no bf16 shader type") was
   based on the identifier `bfloat16`; it needs re-probing with `bfloat`** `[S]+[unverified runtime]`.
   `exo-explore/exo#1766` and `llama.cpp` logs show the same naming trap/confirmation (M4 logs `has bfloat = true`).
   This matters because the project's BF16 artifacts exist (see `probes/results/PERF-01.md`).
2. **Metal 4.1 (fp8/fp4/int2, scale planes) is macOS 27 + Xcode 27 only.** Xcode 26.5/26.6 still emit MSL 4.0;
   a 4.1 binary refuses to load on macOS 26.5. On M4 Max, Rigel measured fp8 `matmul2d` at 0.87–0.94× fp16
   throughput (emulated on shader cores), so 4.1 is not a performance feature on M4 anyway. `[S]` (Rigel;
   local headers: only `Int4`/`UInt4` tensor types at macOS 26.4, no fp8).
3. **On M4 Max, Metal 4's TensorOps/MPP path runs on the ordinary shader cores**, not dedicated matrix hardware.
   Rigel: fp16 MPP peaks 14.8 TFLOP/s at 2048³ (46% of the ~32 TFLOP/s scalar-ALU roofline), beats tuned
   `simdgroup_matrix` by only 1.05–1.21×, and fp8 is slower than fp16. Our own GPU-04 `[M]` agrees (13.93 TFLOP/s
   at 1024³). The biggest MPP win is **epilogue fusion through `cooperative_tensor`** (+6.5–12.9% in-cache). `[S]`
4. **The safest, best-evidenced win on M4 Max is the Metal 4 host submission stack**, not a GPU math unit:
   reusable allocator/buffer + pre-populated `MTL4ArgumentTable` + queue-attached `MTLResidencySet` cut per-step
   CPU encode and synchronous-step latency in third-party M4 Max measurements (encode 74→51 µs; sync p50
   337→206 µs; pipelined 72.7→71.5 µs). Caveat: those measurements change several things at once, so attribution
   to each API is `[unverified]`. `[S]` (tmc/apple metal4-ml-compute); Apple docs state the memory/runtime savings.
5. **Cold start has a large, low-risk lever:** `MTL4PipelineDataSetSerializer` + `MTL4Archive` (or legacy
   `MTLBinaryArchive`) turned 16 fresh-subprocess pipeline loads from 1.377 s to 9.11 ms (151×; legacy) and
   1.377 s-equivalent Metal 4 archive load 2.39 ms (184×) on M4 Max with bit-identical outputs. Total fresh-process
   wall for 16 kernels: 107 ms legacy / 103 ms Metal 4 vs ~1.6 s cold compile. `[S]` (tmc pipeline-cache-bench).
6. **Three operational traps are confirmed on macOS 26:** (a) `MTLCompileOptions.languageVersion` defaults from
   the deployment target, so a minos-14 binary silently gets Metal 3.2 and loses `metal_tensor`/`mpp` (llama.cpp
   #27473, fixed by PR #27461; LM Studio #2040; 2–3× prefill lost on M5); (b) with multiple `MTL4Compiler`
   instances used concurrently on macOS 26.5, the heap can corrupt and crash (Mesa KK_WORKAROUND_11 /
   FB22683138, fixed in macOS 27 beta 5) — **share one `MTL4Compiler` per device**; (c) legacy
   `MTLCounterSampleBuffer` timestamps on macOS 26 can return zeros or be lost if GPU resolve is committed
   before sampling completion (wgpu #9414, reproduced on M4 Max) — use `MTL4CounterHeap` or resolve after completion.
7. **Fast math is the default and is not exact.** MSL defaults to `-fmetal-math-mode=fast` +
   `-fmetal-math-fp32-functions=fast`; `safe` still permits FMA contraction. Pin exact-mode builds to
   `mathMode = .safe`, `mathFloatingPointFunctions = .precise`, and `-ffp-contract=off` (or
   `#pragma METAL fp contract(off)`). Measured costs on M4/M4 Max (third-party): precise functions +14%,
   safe +48% on a transcendental-heavy kernel; contraction-off costs 1.02× on 1024³ f32 matmul but 1.69× on an
   ALU-bound multiply-add chain. `[S]`

---

## 1. Metal 4 API surface: availability, mechanics, LLM relevance

Availability basis unless noted: Apple **Metal Feature Set Tables** (Oct 23 2026) and local macOS 26.5 SDK headers.
M4-series = Apple9 (`supportsFamily(.apple9/.metal3/.metal4)` all true, `[M]` from `probes/results/GPU.md`).
Feature table: Argument tables, command allocators, decoupled queues/buffers, command barriers, dedicated
compilation contexts, pipeline dataset serialization, machine learning encoding, tensors, performance counter
heaps are **Metal 4 / Apple7+**; placement sparse buffers/textures are **Metal 4 / Apple8+**; texture view pools
are **Metal 3 & 4 / Apple7+**; fast resource loading is **Metal 3 & 4 / Apple2+**; residency sets are
**Metal 3 & 4 / Apple6+**. So every feature below is available on M4 Max except items explicitly marked OS 27.
URL: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf

| Feature | What primary sources say | M4 Max / community evidence | LLM relevance & state |
|---|---|---|---|
| **MTL4CommandQueue / CommandBuffer / CommandAllocator** | Decouples buffers from queues; encode buffers on parallel threads; commit an array as a group; allocator memory reset/reused; `MTL4CommandBuffer` reusable after commit; queue "reduces CPU runtime and memory overhead". **No `waitUntilCompleted`** — signal/wait an `MTLSharedEvent` (`MTL4CommandQueue signalEvent:value:` / event wait). Commit accepts `MTL4CommitOptions`. `[S]` Apple *Understanding the Metal 4 core API*, WWDC25 205, local `MTL4CommandQueue.h`, `MTL4CommandBuffer.h`. | tmc `metal4-ml-compute` (M4 Max, macOS 26.6.2, 8 dispatches/step): sync decode step p50 337.4→206.1 µs (1.64×), p99 596.6→348.8 µs, encode mean 74.2→51.2 µs; pipelined ring 72.7→71.5 µs; allocator flat over 200 resets. `[S]` third-party, not reproduced. | **High.** Decode/launch overhead (many small dispatches/token). Safety medium-high; requires residency + explicit barriers (below). `[unverified]` on our kernels. |
| **MTL4ArgumentTable** | Encoders have no per-resource `setBuffer`; table holds bindings by `MTLGPUAddress` (`setAddress:index:`) or `MTLResourceID` (`setResource:bufferIndex:`, `setTexture:index:`, `setSamplerState:index:`); bind with `setArgumentTable(_:stages:)`; Metal snapshots bindings at encode time; sizes fixed by `maxBufferBindCount` etc. Apple: "Metal 4 encoders don't require memory for storing the binding tables for every resource type, at every stage. Each table consumes only the memory it needs… the memory and runtime savings add up with each common resource…". `[S]` Apple core API doc, `MTL4ArgumentTable.h`. | M4 Max tmc encode drop (above) uses pre-populated tables, but is confounded with residency set + allocator reuse. Jirák M4 Max hybrid Mandelbrot: 0.24→0.15 ms (~31% win overall; GPU-only −6%) after switching to Metal 4 command model (arg table + residency set + reusable allocator). `[S]` third-party, not reproduced. | **High** for decode launch. Must keep bound resources alive and resident (address/ID does not retain or make resident). One table can be shared across encoders on different buffers if not mutated concurrently. Snapshot semantics means mutating a table after encoding a dispatch does not affect that dispatch. |
| **MTLResidencySet** | Bulk add/remove `MTLAllocation`s, `commit`, `requestResidency` / `endResidency`, `allocatedSize`; attach to queue (`addResidencySet:`) or command buffer (`useResidencySet:`). Up to **32 unique residency sets per queue** (`MTL4CommandQueue.h:315,325`). Docs: "Adding allocations … requires less overhead than the equivalent methods of a command encoder… **Residency sets don't track hazards**, so you need to account for hazards with fences and events." `[S]` `MTLResidencySet.h`, Apple docs. | **MTL4 requires explicit residency**; missing residency sets cause silent no-op/zeros/writes lost (our GPU-04 `[M]`; tmc `metal4-ml-compute`; Tungsten M5 article). M4 Pro praxis measurement (10,005 textures): per-texture `useResource` encode 12.8–13.5 ms / kernel 12.8–13.5 ms vs queue residency set 32–39 µs encode / 32–39 µs kernel (≈300×); 20,000 textures 52 ms vs 33 µs. `[S]` third-party. | **High** for decode/launch. Pitfall: MLX #3539 on **M4 Max 36 GB** crashed with `AGXG16XFamilyResidencySet::_commitAddedAllocations` / `kIOGPUCommandBufferCallbackErrorOutOfMemory` at seq 1024 during LoRA backward (10.9 GB at seq 512 → >32 GB) — not a graceful allocator error; likely growing residency-set churn. Keep sets bounded, remove/end residency, don't stuff every transient into one giant set. `[S]` |
| **Next-generation barriers / MTLStages / visibility** | **In Metal 4 "the framework considers all resources untracked"**; you must synchronize stages that concurrently touch a modified resource, via barriers with `MTLStages` masks (dispatch, blit, acceleration structure, machineLearning, resourceState…). `barrierAfterQueueStages:beforeStages:visibilityOptions:`, `barrierAfterStages:beforeQueueStages:…`, intra-encoder barrier; `MTL4VisibilityOptionNone` = execution barrier only (no cache flush), `Device`/`ResourceAlias` flush. `[S]` Apple core API doc; `MTL4CommandEncoder.h`. | tmc `dispatch-profiler` (M4 Max, 32 dispatch micro-layer): barrier-serialized 520.29 µs vs independent dispatches with **no inter-dispatch barriers 74.38 µs (7.0× overlap)** in one encoder. `[S]` third-party. | **High** if we know true dependencies: independent heads/tiles can omit full barriers; dependent chain must keep them. Wrong omission = silent races/wrong results. Barrier is the safety line for determinism. |
| **MTLTensor** | Resource + shader type; rank ≤16; dims innermost-first; usage flags Compute/Render/MachineLearning. From device (`newTensorWithDescriptor:error:`) = opaque optimized layout; from buffer (`MTLBuffer makeTensor(descriptor:offset:)`) = zero-copy share with explicit strides. Docs/headers: `strides[0]=1`; ML usage requires `offset=0`, `strides[1]` aligned to 64 bytes (and `>= dims`); sub-byte types require `strides[i]` aligned to 128 bytes for i≥1; rank>2 contiguous for ML. Shader tags `tensor_handle`, `tensor_offset` (slice), `tensor_inline` (pointer view); `copyFromTensor` on `MTL4ComputeCommandEncoder` for GPU-side copies; CPU `replace`/`getBytes`. `[S]` `MTLTensor.h`, Apple docs `makeTensor(descriptor:offset:)`, WWDC25 262, feature tables. | tmc `metal4-ml-compute` M4 Max: standalone 4×64 float32 tensor copy bit-exact; buffer-backed tensor creation true; standalone + buffer-backed tensors available. M4 local headers: `Int4/UInt4` tensor data types at macOS 26.4; no fp8 (that is 27 SDK). `[S]` | **Medium-high** as plumbing for MPP/ML. Zero-copy buffer wrapping is safe if alignment rules met; device-allocated tensor gives opaque layout (don't assume row-major). `tensor_inline.slice()` bug reported in Rigel on 27 beta/Xcode 27 (only (0,0) tile correct) `[unverified]` for our 4.0 toolchain. |
| **MTL4MachineLearningCommandEncoder / Pipeline** | Runs CoreML models inside a Metal command buffer. Offline: CoreML **ML program** (`.mlpackage`) → `metal-package-builder` (Xcode 26+) → `.mtlpackage` → compiled library. Runtime: `MTL4Compiler newMachineLearningPipelineStateWithDescriptor:`; set input dims per unique shape; reflection gives tensor bindings; supply `MTLHeapTypePlacement` heap with `intermediatesHeapSize`; bind tensors in argument table; `dispatchNetworkWithIntermediatesHeap:`. System automatically chooses inference engine (GPU or ANE). Encoder cannot build/modify networks. Requires explicit pipeline state per unique input-dimension combination. `[S]` Apple docs *Machine learning passes*, WWDC25 262, *Running a machine learning model on the GPU timeline*, `MTL4MachineLearningPipeline.h`. | M4 Max end-to-end tmc `metal4-ml-network` (macOS 26.6.2, 2-layer FP32 MLP 16×128→256→128): `.mlpackage`→`.mtlpackage` 1.241 s, ML PSO compile 747 ms, `intermediatesHeapSize` 64 B, max abs err vs CPU 2.8e-7; sync p50 compute ref 193.7 µs vs ML encoder 563.4 µs; ring=3 p50 55.9 µs vs 208.4 µs. `[S]` third-party (tiny model; which engine chosen not identified). | **Low for our custom kernels**; usable for CoreML-exported blocks but 0.75 s compile and higher per-pass latency for small nets. Not a way to run our MSL kernels on ANE. For reference, Orion (M4 Max, private ANE APIs) got 170 tok/s GPT-2 decode vs 283 CPU, with ~2.3 ms IOSurface round-trip per ANE dispatch; GPU path is faster on M4 Max. `[S]` |
| **MTL4Compiler, async tasks, QoS** | Dedicated compiler separate from device; sync/async (`MTL4CompilerTask`) APIs; inherits calling thread QoS or dispatch-queue QoS; system promotes lower-QoS in-flight task if higher-QoS task waits on it; `MTL4CompilerTaskOptions` has `lookupArchives`; explicit peripheral/reflection/validation options on pipeline descriptors; `MTL4LibraryDescriptor.source` compiles MSL source via compiler. `[S]` Apple *Using the Metal 4 compilation API*, `MTL4Compiler.h`. | **Pitfall (macOS 26.5):** Mesa workaround KK_WORKAROUND_11 (ticket FB22683138) — "If multiple MTL4Compiler instances are created and used concurrently, they may corrupt the heap and crash the application"; workaround: one shared compiler per `MTLDevice`; resolved in macOS 27 beta 5. `[S]` Mesa docs. Apple forum: one compiler + serializer capture from many threads crashes (M2 Max, macOS 27.2, Xcode 27.2) in `MultiLevelAirntBinaryCache::getElementAtDestination`; flushing serializer while compiles in flight crashes in `dispatch_data_create_map`; workaround: lock per stage function / serialize capture, wait for tasks. Repro `Aeonitis/metal4-capture-race`. `[S]` | **Medium** for cold-start/precompile. Use it to compile asynchronously with QoS; keep one compiler per device; do not share a serializer across concurrent capture threads; wait before flushing. |
| **MTL4Archive + MTL4PipelineDataSetSerializer** | Serializer captures pipeline data during compile (`CaptureDescriptors` → pipeline script `.mtl4-json` for `metal-tt`; `CaptureBinaries` → `MTL4Archive` via `serializeAsArchiveAndFlushToURL:`). Compiler created with serializer; archive loaded with `device newArchiveWithURL:`; pass via lookupArchives; archive lookup may miss (no matching pipeline, incompatible OS, incompatible GPU arch) and the app must fall back. Binary archives are compatible across Metal 3 and Metal 4. System-wide shader cache also exists; descriptor array ordering affects cache key. `[S]` `MTL4PipelineDataSetSerializer.h`, `MTL4Archive.h`, WWDC25 254, Apple game-porting-toolkit skill. | M4 Max tmc `pipeline-cache-bench` (16 compute kernels, fresh subprocess, source nonce bypasses system cache): legacy `MTLBinaryArchive` cold total 1.687 s → warm 107.2 ms; pipeline creation 1.377 s → 9.11 ms (151×), archive 227.7 KiB, 16/16 bit-identical. Metal 4 serializer + archive: cold total 507.1 ms (incl. serialize 64.4 ms) → warm 102.9 ms; 16× archive load 2.39 ms (184.6×), archive 223.6 KiB, 16/16 bit-identical; MSL mutation invalidated old archive under strict lookup. `[S]` third-party. | **High for cold-start** (launch), low risk with fallback. Must ship a fallback compile path (archive misses across OS/GPU); don't build the archive by concurrent capture into one serializer. |
| **MTL4CounterHeap + GPU timestamps** | Opaque driver-held counter memory; timestamp entries (`MTL4TimestampHeapEntry { uint64 timestamp }`). Write via `MTL4ComputeCommandEncoder writeTimestampWithGranularity:intoHeap:atIndex:` or render encoder afterStage, or command-buffer-level `writeTimestampIntoHeap:atIndex:`; resolve on CPU (`resolveCounterRange:`) after synchronization, or on GPU through a blit-stage resolve (`resolveCounterHeap:withRange:intoBuffer:waitFence:updateFence:`). `MTL4TimestampGranularityRelaxed` = lowest overhead, may sample at encoder boundaries/group timestamps; `Precise` = most detail, may split encoders/cost. `[S]` `MTL4Counters.h`, `MTL4CommandBuffer.h`, Apple docs. | tmc `dispatch-profiler` M4 Max: in-encoder precise timestamps add **+4.121 µs/sample** (33 samples 520.29 µs vs 2-sample 392.54 µs); Metal 3 sample buffer +1.861 µs/sample. `[S]` third-party. wgpu #9414: macOS 26 M3 Pro/M4 Max legacy `MTLCounterSampleBuffer` returns zeros, or GPU `resolveCounters` committed before completion returned valid nonzero ordered data only 4/100 times vs 100/100 when resolved after completion; GPU clock itself works. `[S]` | **Measurement enabler only** (not hot path). Use `MTL4CounterHeap` with relaxed granularity for low-overhead spans, precise only in probes. Do not compare per-dispatch spans taken with different granularity. |
| **MTL4CommitFeedback** | `MTL4CommitOptions addFeedbackHandler:` callback invoked after commit completes; `MTL4CommitFeedback` has `error` (nullable), `GPUStartTime`, `GPUEndTime` (host time seconds). Docs call it debug information. Queue descriptor may set a serial `feedbackQueue` for callbacks. `MTL4CommitOptions` is not thread-safe. `[S]` `MTL4CommitFeedback.h`, `MTL4CommandQueue.h`. | Community use: sushi Metal 4 backend uses a synchronous `FeedbackBox` timing/fault-latch with zero-heap error-only commit options (`SUSHI_METAL4_ERR_FEEDBACK`); measured overhead on M5 Ultra A/B is small (M3 vs M4 wall −13.5 to −16.7% for 3,000 dispatches, sys −35 to −54%) but that comparison bundles many changes. `[S]` third-party PR #764. | **Low-medium**: good for async GPU fault detection and coarse wall timing; not precise per-kernel timing (use counter heap). No `[M]` overhead measured here. |
| **Placement sparse buffers / textures** | Metal 4 / Apple8+. Buffers/textures created without backing pages via `placementSparsePageSize` (16/64/256 KiB); pages allocated from a placement heap and mapped/unmapped with `MTL4CommandQueue updateBufferMappings:heap:operations:count:` / `updateTextureMappings:…`; must barrier against `MTLStageResourceState`; requires heap `maxCompatiblePlacementSparsePageSize` ≥ resource page size; copy mappings available; map/unmap operations walk tiles in X/Y/Z order; shared sparse texture/buffer tiles with same backing heap are not meaningful views of each other's data. `[S]` `MTL4CommandQueue.h`, `MTLTexture.h`, `MTLHeap.h`, feature tables. | No M4 Max LLM measurement found. tmc `heap-kv-allocator` only proves ordinary placement heap + alias, not sparse pages. `[unverified]` | **Low-now / high-complexity**: plausible oversubscription of huge KV cache / out-of-core weights, but sub-page allocation/barrier/alias reasoning is error-prone and no evidence of gain over placement heap + streaming. Park until >RAM headline. |
| **MTLTextureViewPool** | Metal 4 / Apple7+. Preallocated pool of lightweight texture views over textures/buffers (`setTextureView:atIndex:`, `setTextureView:descriptor:atIndex:`, `setTextureViewFromBuffer:descriptor:offset:bytesPerRow:atIndex:`), returns `MTLResourceID`; IDs contiguous per pool and reusable; no dynamic allocation while encoding; reduces footprint vs `MTLTexture` instances. `[S]` `MTLTextureViewPool.h`, Apple core API doc, WWDC25 254. | No LLM use found; third-party tmc surfacecompute only tests IOSurface-backed texture read. `[unverified]` | **Low** for our LLM path (we use buffers/tensors, not image textures). Only relevant if we need texture-unit access to buffer bytes or share IOSurface with another process. |
| **MTLIOCommandQueue + MTLIOCommandBuffer** | Async file→GPU loads (`loadBuffer:offset:size:sourceHandle:sourceHandleOffset:`, `loadTexture:…`, `loadBytes`), file handles via `makeIOHandle(url:)` / compressed `makeIOHandle(url:compressionMethod:)`, concurrent or serial queue, priority high/normal/low, `maxCommandBufferCount`, `maxCommandsInFlight`, optional scratch allocator; I/O command buffers on concurrent queues execute concurrently/out of order; synchronize with GPU via `MTLSharedEvent` wait/signal; `tryCancel`, `status`, `error`. `[S]` `MTLIOCommandQueue.h`, `MTLIOCommandBuffer.h`, WWDC22 10104, Apple *Loading textures and models using Metal fast resource loading*. | M4 Max tmc `fast-weight-loader` (64 MiB, warm page cache): POSIX `os.ReadFile+copy` 4.16 GiB/s, mmap+copy 7.61 GiB/s, single `loadBuffer` 6.29 GiB/s, **batched 16 concurrent loads 23.67 GiB/s** (5.69× over read+copy, 3.11× over mmap+copy), byte/CRC parity exact. tmc `compressed-weight-stream` M4 Max: uncompressed 10.78 GiB/s, `.mtlio` LZ4 1.16 GiB/s, LZFSE 0.55 GiB/s — compression trades throughput for footprint. tmc `async-prefetch-ring` M4 Max: LZ4 serial 361.4 ms → overlapped 133.0 ms (2.72×), GPU idle gap 271.7→45.8 ms, 2-slot placement heap 16 MiB for 128 MiB weights, bit-identical. `[S]` third-party. | **High for cold-start weight load**; batched uncompressed loads are risk-free. Overlapped ring is for out-of-core only (compressed decode is ~1 GiB/s, far below fit-in-RAM path); if model fits in RAM, load once hot and skip compression. Watch `maxCommandsInFlight` / scratch memory; cancellation at CB granularity. |
| **Async blit/compute overlap, multiple queues** | `MTL4ComputeCommandEncoder` is a unified encoder: dispatch + blit/copy/fill + acceleration-structure work, with `stages` property and per-stage barriers (`MTLStageBlit`, `MTLStageDispatch`). Apple docs: `MTL4CommandQueue` commits buffers as a group and can be encoded on separate worker threads; synchronize work across queues with `MTLEvent` (within GPU) or `MTLSharedEvent` (CPU/other devices); events work with any combination of `MTLCommandQueue` and `MTL4CommandQueue`. MPP guide: on Apple silicon (M5) "threadgroup memory staging isn't necessary" and "kernels don't require any explicit software pipelining… Metal achieves this execution overlap naturally with sufficient thread occupancy". `[S]` `MTL4ComputeCommandEncoder.h`, `MTL4CommandEncoder.h`, Apple core API doc, MPP guide. | tmc dispatch-profiler shows intra-encoder overlap of independent dispatches (7×). tmc async-prefetch-ring shows IO-queue ↔ compute-queue overlap via `MTLSharedEvent` (above). No M4 Max measurement found for two compute queues overlapping prefill/decode; the classic Metal behavior is that command buffers in one queue execute in order while separate queues can overlap. `[unverified]` for our multi-queue plan. | **Medium**. Potential to overlap weight prefetch/IO with compute, or split independent head work across queues; must keep deterministic reduction order. Our existing GPU probe `[M]` shows per-dispatch and barrier costs are small (~0.7 µs) but per-command-buffer sync is ~100–200 µs; pipelining is where the win lives (tmc M4 Max sync vs ring). |
| **Dynamic libraries, linking, specialization, function constants** | Metal 4 adds static IR linking (`MTL4StaticLinkingDescriptor`: functionDescriptors, privateFunctionDescriptors, groups), binary function linking (`MTL4PipelineStageDynamicLinkingDescriptor`: binaryLinkedFunctions, preloadedLibraries; no cross-function inline, compile-time saving, runtime call overhead), specialized function descriptors (`MTL4SpecializedFunctionDescriptor.constantValues`), `MTLLibraryTypeDynamic`/`MTLDynamicLibrary` (Metal 3+). MPP guide recommends function constants/alignment checks and static extents to eliminate bounds checks; pipeline descriptors ordering affects system cache key. `[S]` `MTL4LinkingDescriptor.h`, `MTL4SpecializedFunctionDescriptor.h`, `MTLLibrary.h`, Apple game-porting-toolkit skill. | No M4 Max LLM measurement found. Pipeline-cache-bench covers archives, not dynamic libraries. `[unverified]` | **Low-medium**: shape/alignment specialization via function constants may help kernel codegen (and our shapes are compile-time constants anyway); dynamic library/binary linking is mainly a cold-start/architecture-size tool, not a runtime speed win. |
| **MTLHeap placement / aliasing / purgeable / hazard tracking** | `MTLHeapTypePlacement`, `newBufferWithLength:options:offset:` (or heap placement create), `heapBufferSizeAndAlignWithLength:options:`; overlapping placement ranges are implicitly aliased; `makeAliasable` is irreversible and applies to future suballocations; heap hazard tracking defaults to **untracked** (for optimal perf do explicit `MTLFence`/`MTLEvent`); `setPurgeableState` volatile/nonvolatile; placement heap can be committed in bulk to a residency set. `[S]` `MTLHeap.h`, `MTLResource.h`. | M4 Max tmc `heap-kv-allocator` (64 active 256 KiB blocks in a 16 MiB placement heap, 2,000 alloc/free): device `newBuffer` 27.59 µs/alloc vs placement suballoc **2.06 µs/alloc (13.38×)**; exact heap-offset alignment verified; `MakeAliasable` alias read/write verified; purgeable round-trip verified; residency set covers heap. `[S]` third-party. | **Medium** for KV/scratch allocation overhead & memory reuse; must not alias live data. Our runtime can likely preallocate everything (then gain ≈0); useful if paged KV or dynamic scratch allocation happens per token. MLX #3539 is a caution on residency churn. |
| **bytesNoCopy / IOSurface / zero-copy** | `newBufferWithBytesNoCopy:length:options:deallocator:` wraps an existing VM region (must be page-aligned pointer and page-aligned length; docs say memory not from `malloc`; on Apple silicon `vm_page_size` = 16 KiB). `newTextureWithDescriptor:iosurface:plane:` wraps an IOSurface as a texture. A buffer-backed `MTLTensor` shares the buffer's storage with offset/stride constraints. `[S]` Apple docs `makeBuffer(bytesNoCopy:length:options:deallocator:)`, `MTLDevice.h`, `MTLTensor.h`. | tmc `surfacecompute` proves two processes share an IOSurface and the GPU reads the producer's pages via `newTextureWithDescriptor:iosurface:plane:` with no copy (64 MiB 15.5 GiB/s GPU vs 9.7 CPU mapped; 256 MiB 30.9 vs 10.6; native ObjC equal within 0.4%). One report notes a misaligned pointer (64 B past page) still produced a working buffer on M4 macOS 27.0.1, so contract violation is not reliably diagnosed — do not rely on it. `[S]` third-party / `[unverified]` for misalignment behavior. | **Medium-low**: zero-copy mmap of weights into shared `MTLBuffer` can eliminate a 19.5 GB copy at load if weights are already page-aligned on disk/mmap; must round mmap outward to page boundaries and pass offset/strides to kernels (as one practitioner does). IOSurface path is relevant only for ANE/private or cross-process sharing, not for our direct `MTLTensor` weights. |

### Local SDK / toolchain facts worth keeping (checklist)

- `MTLLibrary.h` (Xcode 26.6):
  - `MTLMathMode`: `Safe=0`, `Relaxed=1`, `Fast=2`; docs: Safe "Disables unsafe floating-point optimizations"; Relaxed "aggressive, unsafe … preserves infs and nans"; Fast "aggressive, unsafe". `MTLMathFloatingPointFunctions`: `Fast=0`, `Precise=1` (default Fast). `fastMathEnabled` deprecated → `mathMode`. `mathMode` / `mathFloatingPointFunctions` available macOS 15+; `preserveInvariance` available macOS 11+; `preprocessorMacros`, `languageVersion` (`version4_0` = macOS 26.0+), `libraries`, `installName` for dynamic libs, `requiredThreadsPerThreadgroup` (macOS 26+, must equal dispatch threadsPerThreadgroup if non-zero).
- `MTL4MachineLearningPipeline.h`: `intermediatesHeapSize` read-only; reflection bindings; `setInputDimensions:atBufferIndex:`.
- `MTL4CommandQueue.h`: queue error enum includes `Timeout`, `NotPermitted`, `OutOfMemory`, `DeviceRemoved`, `AccessRevoked` ("system revokes GPU access because it's responsible for too many timeouts or hangs"), `Internal`. On timeout/hang, `AccessRevoked` is the fatal state to avoid; use short watchdog timeouts and no infinite loops. `[S]`
- `MTL4CommandBuffer.h`: `resolveCounterHeap:withRange:intoBuffer:waitFence:updateFence:` runs in **MTLStageBlit** — barrier against it before reading; CPU resolve needs shared-event wait. `writeTimestampIntoHeap:atIndex:` captures timestamp after prior work, work after may already start. `[S]`
- `MTL4CommandQueue.h` sparse: `updateBufferMappings` requires heap `maxCompatiblePlacementSparsePageSize >= buffer.placementSparsePageSize`; mapping updates need `MTLStageResourceState` barrier; copy mappings require same page size and no simultaneous aliased tiles. `[S]`
- `MTLHeap.h`: `hazardTrackingMode` default for heaps = untracked; `makeAliasable` cannot be reverted. `[S]`

---

## 2. MSL / compiler: exactness, bfloat, tensors, MPP

### 2.1 Math modes, contraction, invariance

Primary: MSL 4.1 spec §1.6.3–1.6.4 (https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf),
`MTLLibrary.h`, plus third-party M4 measurements below.

- Defaults: `-fmetal-math-mode=fast`, `-fmetal-math-fp32-functions=fast`. Fast math allows: no NaNs, no INFs,
  no signed zeroes, reciprocal instead of division, reassociation, contraction across statements. `relaxed`
  keeps INF/NaN but still allows no-signed-zero/reciprocal/reassociate/contract. `safe` prevents transformations
  that change results **but sets FP contract to on**, so `a*b+c` may still become an FMA. `[S]` MSL 4.1 §1.6.3.
- To pin a multiply-add unfused: `-ffp-contract=off` or `#pragma METAL fp contract(off)` (also
  `#pragma STDC FP_CONTRACT OFF`, `#pragma METAL fp math_mode(safe)`); explicit `fma()` still fuses. `[S]`
  MSL 4.1; `#pragma` accepted at file scope or start of a compound statement.
- `-fno-fast-math` = precise functions + safe mode (still may contract unless contract off). `[S]`
- `-fmetal-rtz-fp-conversion` (Metal 4.1, not available on our 26.6 toolchain) changes default float-to-float
  conversion rounding from RTNE to RTZ for compatibility with non-Metal APIs. `[S]` MSL 4.1 (future).
- `preserveInvariance` / `-fpreserve-invariance`: preserves `[[invariant]]` computations; may block optimizations
  and cost performance. Relevant to vertex shaders, not core ML kernels. `[S]` `MTLLibrary.h`, MSL 4.1 §1.6.4.
- Introspecting AIR: `xcrun metal -std=macos-metal4.0 -O2 -fmetal-math-mode=<mode> -S -emit-llvm` makes flags
  visible: fast → `fast`; relaxed → `reassoc nsz arcp contract afn`; safe → none, but `llvm.fmuladd` still
  emitted; safe + `-ffp-contract=off` → no fmuladd. `[S]` wgpu #10867 comment (M5 Pro / macOS 27.2, emitted AIR).
  This is the practical test for our exact-mode kernel twin.
- Measured cost on M4 (wgpu #10867, M4 macOS 27.2, wgpu-hal patched, 1080p compute kernel):
  defaults (fast/fast) 4.31 ms, worst error ~2 codes; precise functions only 4.92 ms (+14%), 1 code;
  safe mode only 6.36 ms (+48%), 1 code; safe + precise 6.95 ms, 1 code. Ordering: `safe` dominates cost;
  preciseness fixes most divergence on transcendental-heavy code. `[S]` third-party, not reproduced.
- Measured on **M4 Max** (ocannl #1836, macOS 27.2.1, metalfe 32023.922): `(a*b)+c` with
  `a=b=1+2^-12, c=-(1+2^-11)` gives `2^-24` (fused) with no pragma, `0` with `#pragma METAL fp contract(off)`
  or `#pragma STDC FP_CONTRACT OFF`; explicit `fma()` stays fused. Cost: naive 1024³ f32 matmul 1.02×; ALU-bound
  multiply-add chain 1.69×. `[S]` third-party, not reproduced.
- Implication for our ladder: exact-mode compiled plans should set `mathMode=.safe`,
  `mathFloatingPointFunctions=.precise`, `languageVersion=.version4_0`, and disable contraction; verify AIR has
  no `llvm.fmuladd`/fast flags for non-fused points. FAST mode may opt into fast/precise individually only with
  measured cost (L4). Note that transcendental ops in precise mode still have bounded ULP, not 0-ULP; exact
  comparisons against CPU twin need matching implementations.

### 2.2 `languageVersion` default trap (high priority)

- Runtime `newLibraryWithSource:` with no `MTLCompileOptions.languageVersion` defaults from the **calling
  binary's deployment target**, not the OS. A binary built with minos 14.0 / SDK 14.5 gets Metal 3.2, where
  `metal_tensor` / `mpp` do not exist. `[S]` llama.cpp PR #27461, LM Studio bug #2040, issue #27473.
- Symptoms: `error: use of undeclared identifier 'mpp'` swallowed into "tensor API not supported"; M5 prefill
  2–3× slower when tensor API silently disabled. Fix in llama.cpp requested Metal 4.0 when `has_tensor` and added
  guard clearing `has_tensor` for external precompiled metallibs without tensor kernels (else host dispatches
  tensor tile sizes into simdgroup kernels → garbage/inf on M5 Max). `[S]` llama.cpp PR #27461.
- On M4, llama.cpp intentionally disables the Tensor API by default: comments in `ggml-metal-device.m` record
  M2 Ultra ~5% slower and **M4, M4 Max no significant difference**, so it enables only M5+/A19+ (`Apple10`);
  env override `GGML_METAL_TENSOR_ENABLE=1` / `GGML_METAL_TENSOR_DISABLE=1`. `[S]` llama.cpp PR #16634 and
  current `ggml-metal-device.m` lines 1117–1141. This is a useful sanity check against over-optimism about MPP
  on M4, though it reflects their implementation, not a hardware limit.

### 2.3 `simdgroup_matrix` shapes and bfloat

- MSL 4.1 spec §2.4: `simdgroup_matrix<T,Cols,Rows>` with T ∈ {`half`, `bfloat` (Metal 3.1+), `float`} and
  **Cols = Rows = 8 only**: `simdgroup_half8x8`, `simdgroup_bfloat8x8`, `simdgroup_float8x8`. No public
  16×16 / 8×16 / 16×8 shader type. Local toolchain header `metal_simdgroup_matrix` has
  `_valid_simdgroup_matrix_size` accepting only (8,8), and `simdgroup_bfloat8x8` under `__HAVE_BFLOAT__`. `[S]`
- The Mojo `modular` Apple MMA backend claims a 16×16×16 Apple intrinsic on M5+ (Metal 4.0 / AIR 2.8.0) with
  bf16/fp16/fp32/fp8 inputs and 8×8 on all generations for float only. That is an undocumented AIR-level
  capability, not exposed by MSL 4.1 or our headers; **not usable from public MSL on M4** `[unverified]`.
- `simdgroup_matrix` is deprecated-by-guidance in MSL 4.1 §6.8 ("consider Tensors and MPP"), but on M4 it is
  within ~1.05–1.21× of MPP (Rigel) and within noise for many shapes (llama.cpp). Existing `[M]` probes:
  simdgroup fp16/fp32 peak ~15.0 TFLOP/s at 8×8×8; MPP half×half→fp32 13.93 TFLOP/s at 1024³, 12.70 at 4096³
  (GPU-03/04). `[M]` (probes/results/GPU.md).
- **bfloat compile check (this packet, local toolchain 32023.883, `-std=metal4.0`):**
  - `bfloat` scalar, `simdgroup_bfloat8x8` + `make_filled_simdgroup_matrix<bfloat,8,8>` +
    `simdgroup_multiply_accumulate(float accum, bf16 A, bf16 B, float accum)` compiled to `bf2.air` rc=0. `[S]`
  - MPP `matmul2d` with `tensor<device bfloat,…>` A/B and `tensor<device float,…>` C compiled rc=0. `[S]`
  - MPP `matmul2d` with `tensor<device half,…>` A, `tensor<device int4b_format,…>` B,
    `tensor<device float,…>` C compiled rc=0. `[S]`
  - `static_assert(__HAVE_BFLOAT__ == 1)` and `static_assert(__HAVE_TENSOR__ == 1)` compiled under MSL 4.0. `[S]`
  - **Not run on GPU**; runtime correctness/throughput on M4 Max is `[unverified]`. Prior GPU-03 `[M]` tested
    `bfloat16` (reserved/incomplete) and concluded no bf16 type; that conclusion is corrected by the above.
  - Feature-set tables list `MTLDataType.bfloat (brain float) scalar and vector cases` under Apple6+; Tech Talk
    #111432 says bfloat tensor support was added in OS 26.1, cooperative tensors as matmul inputs in 26.3, and
    4-bit/8-bit integer tensors in 26.4 — all present on macOS 26.5.2. `[S]`
  - `bfloat16` / `bfloat16_t` are **not** MSL type names; exo #1766 and MLX forks fail on exactly this; `bfloat`
    is the keyword. (`llama.cpp` device init logs `has bfloat = true` on M4.) `[S]`

### 2.4 Cooperative tensors, TensorOps, quantized formats

- `cooperative_tensor<ElementType, Extents, Layout>`: thread-private register distribution across SIMD-groups
  in a threadgroup; layout is device-specific/opaque; not allowed in aggregate types. Created via
  `matmul2d` helpers: `get_destination_cooperative_tensor<…>()`, `get_left_input_cooperative_tensor<…>()`,
  `get_right_input_cooperative_tensor<…>()` (inputs require execution_simdgroup scope; OS 26.1+ per MSL spec
  table and Tech Talk says 26.3 for general input support), plus row/column reduction helpers. `matmul2d` writes
  to a cooperative destination without device memory round trip; cooperative input skips threadgroup memory
  staging for custom dequant/fusion. `[S]` MSL 4.1 §2.22.3, §7.2.1 tables 7.5, `metal_cooperative_tensor`,
  Tech Talk #111432.
- **Requirement:** all threads in the execution scope must call `op.run`; threadgroup/copy barriers needed for
  device/threadgroup tensor reads after op; `requiredThreadsPerThreadgroup` must match dispatch size if set.
  Tungsten reports that pipelines built via legacy `newComputePipelineStateWithFunction:` silently mis-dispatch
  cooperative-tensor kernels and that setting `requiredThreadsPerThreadgroup` on
  `MTL4ComputePipelineDescriptor` fixed it on M5 Max. Local `MTLLibrary.h` shows the property on pipeline
  descriptors for macOS 26; use the Metal 4 path + required threadgroup size for cooperative kernels. `[S]`
  Tungsten M5 article; `[unverified]` on M4.
- **Rigel M4 Max characterization (Metal 4.1 on macOS 27 beta, Xcode 27):** opaque cooperative fragment layout
  recovered as repeating 8×8 base fragments (2·(M/8)(N/8) elements per lane in one SIMD-group); accumulator
  ≥fp32; MPP vs tuned simdgroup 1.05–1.21×; epilogue fusion (bias+GELU in-register on cooperative destination)
  +12.9% at 1024³ and +6.5% at 2048³ vs decomposed path; scalar FlashAttention 9× slower than decomposed and
  matrix-unit/split-K FlashAttention still 3.6–5× slower at S ≤ 8192 (overhead-bound by small tiles/barriers on
  M4's high bandwidth). `[S]` Rigel, not reproduced.
- **MPP tuning guide (Apple, 2026-03-16, written for M5 neural accelerators):** avoid threadgroup staging and
  explicit software pipelining—occupancy overlaps memory and compute naturally; start 2×2 simdgroup threadgroup
  tile, SM=SN=32 for 16-bit operands, BK=128, Morton order for L2 reuse, periodic threadgroup barriers in K
  loops, use static tensor extents/function constants for aligned tiles to avoid bounds checks; uses
  `execution_simdgroup` or `execution_simdgroups<N>`. `[S]` MPP guide §2. M4 should retest, not copy, the M5
  tile heuristics.
- **`relaxed_precision`:** `matmul2d_descriptor(m,n,k,transpose_left,transpose_right,relaxed_precision,mode)`,
  default **false**; true allows implementation to truncate mantissa for float data types before multiply (for
  speed/accuracy tradeoff). M5/NAX only relevant in practice; MLX hardcodes `relaxed_precision=true` in its NAX
  `nax.h` descriptor. MLX #3534 reports M5 float32 matmul error vs torch CPU up to 5.2e-2 (mean 9.8e-3) with
  MLX 0.30+ vs M4 3.8e-5; M6 issue #4627 reports fp32 MLX defaults to truncated 10-bit TF32-like mantissa on
  M5. On M4, keep `relaxed_precision=false`; never enable for exact mode. `[S]` MSL 4.1 table 7.4, MLX source &
  issues.
- **Formats available on M4 / macOS 26.5.2:** from local MPPTensorOpsMatMul2d.h + MSL 4.1 table 7.3 + Tech Talk:
  - Metal 4.0 (OS 26.0): half/float/int8/uint8 combinations; bfloat rows (OS 26.1+) including bfloat×bfloat,
    bfloat×float, bfloat×int8/uint8, bfloat×half; M4 uses shader fallback. `[S]` + local compile.
  - OS 26.4: `int4b_format` / `uint4b_format` packed 4-bit B operands with half/bfloat/char/uchar A and
    half/float/int accumulators; tensor limits table says 4-bit formats block size 32 elements, min 2 elements
    per get/set, rank 0–16, row stride 256 elements, slice alignment 2 elements, buffer offset 128 bytes. `[S]`
    local headers/spec/feature tables; compile check above. Runtime on M4 `[unverified]`.
  - OS 27 / Metal 4.1: float8 e4m3/e5m2, fp4 e2m1, int2/uint2, `tensor_blockwise` MX scale planes
    (UE8M0 scales with block 32×1, multiplane tensors), int8/uint8 native quantized rows in 26.4, new data types
    in 27. Not available on our OS/toolchain; on M4, Rigel measured fp8 0.87–0.94× fp16 throughput. `[S]`
    WWDC26 330, MSL 4.1 table 2.24, Rigel.
  - MLX #4627 (Oct 2026, M6/M5): MPP `matmul2d` fp16 13.6 TF/s vs int8×int8→i32 26.9 TOPS (1.98×) vs fp8
    28.7–30.6 TOPS (2.1–2.25×) on M6; M5 staged int8 probe 1.30–2.1× over stock 4-bit; MXFP8 scale-plane path
    only ~1.3 TOPS/core vs plain fp8 2.55 on M6 — "driver-side gap". This is next-gen hardware; on M4 there are
    no extra matrix lanes (Rigel), so expect unpack overhead, not 2×. `[S]` third-party.
- **Simdgroup async copy / DMA:** the earlier undocumented `simdgroup_async_copy` (`__asm("air.simdgroup_async_copy_2d…")`)
  was never in public MSL; Metal 4 rejects `__asm("air.*")`, and MSL 4.1 spec has no async copy intrinsic.
  Community notes M1-era bug where an async copy whose result was never read hung the GPU until reboot.
  Do not use; rely on cooperative loads/occupancy. `[S]` metalworking glossary + Percisely essay + absence in
  MSL 4.1 text; `[unverified]` for any sanitized replacement on M4.

### 2.5 Atomics, fences, memory scopes

- `atomic_thread_fence(mem_flags flags, memory_order order, thread_scope scope = thread_scope_device)` exists on
  Apple silicon from Metal 3.2; scopes: thread, simdgroup, threadgroup, device; flags select address space
  (threadgroup, threadgroup_imageblock, object_data, device, texture). MSL 4.1 adds memory_order values for
  atomics, fences, threadgroup/simdgroup barriers (Metal 4.1). `[S]` MSL 4.1 §6.16.2–6.16.3.
- Relevant only for cross-threadgroup protocols (split-K counters, decoupled look-back, persistent kernels).
  For normal deterministic reductions prefer deterministic chunk order/fixed tree rather than fences. M4
  supports barriers and atomic fences (Apple7+ atomics features in feature tables). `[S]`

---

## 3. Third-party measurements on M4 / M4 Max / M5 (with environment and caveats)

All rows are `[S]` (reported by source, not reproduced by us) unless noted; do not treat as `[M]`.

| Source / env | Claim / number | URL |
|---|---|---|
| **Rigel** arXiv 2606.12765 — M4 Max 64 GB, macOS 27.0 beta (26A5353q), Xcode 27; R=300 cells, float64 refs | fp16 MPP `matmul2d` 14.8 TFLOP/s at 2048³; 12.7 at 1024³ (rare 6.4 tail); 512³ bimodal ~4.65/6.5 TF. MPP beats naive tiled GEMM 2.9–5.5×, tuned `simdgroup_matrix` 1.05–1.21×. fp8 E4M3 MPP = 0.871/0.927/0.941× fp16 at 512/1024/2048; fp4/fp8 OCP-exact, E4M3 saturates to ±448; accumulator ≥fp32. Epilogue fusion +12.9% (1024³) / +6.5% (2048³). FlashAttention decomposed beats their fused scalar (9×) and matrix-unit/split-K (3.6–5×) at S≤8192. `tensor_inline` inner stride must be 128-byte aligned; `tensor_inline.slice()` did not offset reads in their version. Metal 4.1 requires Xcode 27 + macOS 27. | https://arxiv.org/abs/2606.12765 · https://arxiv.org/html/2606.12765 |
| **MLX #3539** — M4 Max 36 GB, macOS 26.2, MLX 0.31.2 | LoRA on Qwen3.5-4B-4bit: seq 512 OK (10.92 GB peak); seq 1024 fails with `kIOGPUCommandBufferCallbackErrorOutOfMemory` in `AGXG16XFamilyResidencySet::_commitAddedAllocations`, >32 GB before crash; not graceful. | https://github.com/ml-explore/mlx/issues/3539 |
| **MLX #3534** — M4 vs M5, macOS 26.3.1, MLX 0.31.2 | float32 matmul/sdpa max abs diff vs torch CPU: M4 3.815e-5 vs M5 5.196e-2; M5 precision regression since MLX 0.30 (NAX relaxed precision). | https://github.com/ml-explore/mlx/issues/3534 |
| **MLX #3586** — M5, macOS 26.5, metalfe 32023.883 | Local MLX build with Xcode 26.5 toolchain mis-compiles NAX GEMM; 8-bit MiniCPM emits gibberish; PyPI artifact built with SDK 26.4 is fine. M4 uses no NAX path, but shows toolchain drift sensitivity. | https://github.com/ml-explore/mlx/issues/3586 |
| **MLX #4627** — M6 / M5 Air/M5 Max | Quantized NAX prefill stages weights as fp16 (cap 13.6 TF/s vs int8 26.9 TOPS, fp8 28.7–30.6 TOPS on M6); staged-int8 1.53× at 2048×4096×4096, 1.30× at 8192×16384×4096 on M6, ~2.1× on M5; FP8 per-row-scaled model 1.72× over bf16 / 1.29× over 4-bit prefill at N=2048, +0.71% worst-domain PPL. | https://github.com/ml-explore/mlx/issues/4627 |
| **MLX PR #4712** (merged Oct 2026) | `qmv_mma` (M1–M4, 8×8 simdgroup) / `qmv_nax` for 6–16 rows: ~3× on M1/M2, ~2× newer; M5 Max batch 8 1.66×, batch 16 2.00–2.10× generation tok/s, batch 1 unchanged. Relevant for speculative/batched decode rows 6–16. | https://github.com/ml-explore/mlx/pull/4712 |
| **llama.cpp PR #16634** (merged Nov 2025) | Initial Metal 4 tensor API. Device gating: M2 Ultra ~5% slower, M4/M4 Max "no significant difference"; Tensor API enabled by default only for Apple10 (M5+/A19+), env overrides. | https://github.com/ggml-org/llama.cpp/pull/16634 |
| **llama.cpp PR #27461** / issue #27473, LM Studio #2040 | `MTLCompileOptions.languageVersion` unset → minos 14 SDK 14.5 defaults to Metal 3.2 → `mpp`/`dextents` undeclared → tensor API disabled; on M5 2–3× prefill lost. Fix: request Metal 4.0 when has_tensor; clear has_tensor if external metallib lacks tensor kernels. LM Studio fixed root cause in later builds; b9592 works. | https://github.com/ggml-org/llama.cpp/pull/27461 · https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2040 |
| **exo #1766** — M4, macOS 26.3, toolchain v17.3 (metalfe 32023.864) | `bfloat16_t` unknown; `bfloat16` is reserved incomplete type. Confirms MSL keyword is `bfloat`, not `bfloat16`. | https://github.com/exo-explore/exo/issues/1766 |
| **wgpu #10867** — M4 macOS 27.2 (and M5 Pro for AIR table) | math mode costs: defaults 4.31 ms, precise functions 4.92 ms (+14%), safe 6.36 ms (+48%), safe+precise 6.95 ms on 1080p kernel; AIR flags per mode. | https://github.com/gfx-rs/wgpu/issues/10867 |
| **ocannl #1836** — M4 Max, macOS 27.2.1, metalfe 32023.922 | `#pragma METAL fp contract(off)` / STDC / clang spellings disable fusion of `(a*b)+c`; explicit `fma` stays fused; costs 1.02× on 1024³ f32 matmul, 1.69× on ALU-bound mul-add chain. | https://github.com/ahrefs/ocannl/issues/1836 |
| **wgpu #9414** — M3 Pro / confirmed M4 Max macOS 26.5 | Legacy `MTLCounterSampleBuffer` timestamps return zero or incomplete on macOS 26; GPU resolve committed before sampling completion valid only 4/100 vs 100/100 when encoded/committed after completion; clock itself works. | https://github.com/gfx-rs/wgpu/issues/9414 |
| **tmc/apple `metal4-ml-compute`** — M4 Max, macOS 26.6.2 | Metal 4 sync decode step 206.1 vs 337.4 µs p50 (1.64×), p99 348.8 vs 596.6 µs; encode 51.2 vs 74.2 µs; pipelined 71.5 vs 72.7 µs; bit-identical vs Metal 3; allocator flat 0 B over 200 resets. | https://github.com/tmc/apple/blob/main/examples/metal/metal4-ml-compute/README.md |
| **tmc/apple `metal4-ml-network`** — M4 Max, macOS 26.6.2 | CoreML MLProgram → `.mtlpackage` 1.241 s; ML PSO compile 747 ms; ML encoder sync p50 563.4 µs vs compute 193.7 µs; ring=3 208.4 vs 55.9 µs; parity 2.8e-7. `.mlpackage` rejected by `NewLibraryWithURL`; only `.mtlpackage` accepted. | https://github.com/tmc/apple/blob/main/examples/metal/metal4-ml-network/README.md |
| **tmc/apple `pipeline-cache-bench`** — M4 Max, macOS 26.6.2 | 16 kernels: legacy archive warm reload total 107.2 ms vs cold 1687 ms (pipeline creation 151×); MTL4 serializer+archive warm 102.9 ms vs cold 507.1 ms (16× load 2.39 ms, 184.6×); 16/16 bit-identical; archive ~228 KiB; source mutation invalidated cache. | https://github.com/tmc/apple/blob/main/examples/metal/pipeline-cache-bench/README.md |
| **tmc/apple `fast-weight-loader`** — M4 Max, macOS 26.6.2, 64 MiB warm page cache | `MTLIO` batched 16: 23.67 GiB/s (2.640 ms) vs single `loadBuffer` 6.29 GiB/s vs mmap+copy 7.61 GiB/s vs ReadFile+copy 4.16 GiB/s; exact CRC parity. | https://github.com/tmc/apple/blob/main/examples/metal/fast-weight-loader/README.md |
| **tmc/apple `compressed-weight-stream` / `async-prefetch-ring`** — M4 Max | `.mtlio` LZ4 1.16 GiB/s / LZFSE 0.55 GiB/s (uncompressed 10.78 GiB/s); ring LZ4: 361.43→132.99 ms (2.72×), 16 MiB heap for 128 MiB weights (8× reduction), bit-identical. LZFSE ring 1820.7→1373.9 ms (1.33×). | https://github.com/tmc/apple/blob/main/examples/metal/compressed-weight-stream/README.md · https://github.com/tmc/apple/blob/main/examples/metal/async-prefetch-ring/README.md |
| **tmc/apple `heap-kv-allocator`** — M4 Max | 2000 alloc/free of 256 KiB blocks: device buffer 27.59 µs vs placement suballocation 2.06 µs (13.38×); alias/purgeable/offset alignment verified. | https://github.com/tmc/apple/blob/main/examples/metal/heap-kv-allocator/README.md |
| **tmc/apple `dispatch-profiler`** — M4 Max | MTL4 precise timestamp overhead +4.121 µs/sample; 33-sample serialized span 520.29 µs vs 2-sample 392.54 µs; concurrent no-barrier 32 dispatch 74.38 µs vs barrier-serial 520.29 µs (7×). Metal 3 sample overhead +1.861 µs/sample. | https://github.com/tmc/apple/blob/main/examples/metal/dispatch-profiler/README.md |
| **tmc/apple `icb-decode-graph`** — M4 Max | 128-layer decode synthetic: CPU encode 1633.65→61.48 µs/step (26.6×) with ICB replay; GPU counter 679.6→840.8 µs (worse); wall 7969→2239 µs (3.56×); bit-exact. Shows host-encode savings do not always translate to GPU time. | https://github.com/tmc/apple/blob/main/examples/metal/icb-decode-graph/README.md |
| **Jirák M4 Max blog** | Hybrid CPU/GPU Mandelbrot: Metal 3 hybrid 0.24 ms → Metal 4 command model 0.15 ms (31% win; same kernel, bit-identical; GPU-only −6%). | https://performance.jakubjirak.com/ |
| **praxis M4 Pro** (macOS 27.0.1) | 10,005 textures: per-texture `useResource` encode/kernel ~12.8–13.5 ms; queue residency set ~32–39 µs (≈300× reduction); 40k textures 202 ms vs ~37 µs. | https://github.com/gariasf/praxis/blob/main/docs/research/bindless-residency-cost.md |
| **Mesa KosmicKrisp workarounds** (macOS 26.5) | KK_WORKAROUND_11: multiple concurrent `MTL4Compiler` instances corrupt heap/crash; keep one per device; resolved in macOS 27 beta 5; ticket FB22683138. | https://docs.mesa3d.org/drivers/kosmickrisp/workarounds.html |
| **Apple Developer Forums** (M2 Max macOS 27.2 / Xcode 27.2, FB25478288) | Concurrent capture into one `MTL4PipelineDataSetSerializer` crashes in `MultiLevelAirntBinaryCache::getElementAtDestination`; flushing while compiles in flight crashes in `dispatch_data_create_map`; repro `https://github.com/Aeonitis/metal4-capture-race`; workaround per-stage-function lock / single-thread capture and wait. | https://developer.apple.com/forums/tags/graphics-and-games |
| **Apple Developer Forums** (M5 Pro macOS 26.5; not M4) | `AGXMetalG17X` crashes `kIOGPUCommandBufferCallbackErrorOutOfMemory` for 1.5–4.5 GB working sets with 17.76 GB reported available, affecting MLX and llama.cpp. Cautionary next-gen driver bug; version-specific, not observed for M4 inference in our sources. | https://developer.apple.com/forums/tags/metal?page=2 |
| **Tungsten M5 Max** (macOS 26.4.1) | `matmul2d` vs simdgroup M=64 2.7 vs 10.3 TF (0.26×), M=128 5.2 vs 11.1, M=256 8.7 vs 11.8, M=512 13.9 vs 12.0 (1.16×), M=1024 18.9 vs 11.8 (1.61×); crossover M≈400; on M5 only. Legacy pipeline path mis-dispatches cooperative tensors; set `requiredThreadsPerThreadgroup` on MTL4ComputePipelineDescriptor. NVFP4 dequant-to-half+matmul2d 13.6 TF vs 18.9 TF F16 at M=1024 (~72%). | https://github.com/tungsten-lang/tungsten/blob/main/doc/articles/metal4-matmul2d-on-m5-max.md |
| **Orion** arXiv 2603.06728 (M4 Max, ANE) | GPT-2 124M decode: ANE 170 tok/s vs CPU 283; ~2.3 ms IOSurface round-trip per ANE dispatch dominates decode; ANE prefill cached 165 tok/s; first-call compile ~1015 ms. | https://arxiv.org/abs/2603.06728 |
| **vllm-mlx** arXiv 2601.19139 (M4 Max 128 GB) | MLX native continuous batching beats llama.cpp by 21–87% throughput and scales 4.3× at 16 concurrent requests; fixed per-token overhead is a large share for small models. | https://arxiv.org/abs/2601.19139 |
| **BaseRT** arXiv 2607.00501 (M4 Pro 16-core, M3) | Native Metal runtime with low-overhead dispatch: 1.04–1.56× decode over llama.cpp and 1.01–1.35× over MLX; biggest gains on small models (fixed per-token overhead), narrowing on MoE. | https://arxiv.org/abs/2607.00501 |

---

## 4. Top 10 candidate features (ranked by expected inference value × safety)

Scoring: Value ∈ 1–5 across decode/prefill/launch/cold-start/determinism (weighted toward our M4 Max LLM path);
Safety ∈ 1–5 (1 = risky/new driver path, 5 = documented, deterministic, easy fallback). Score = V × S. Ties are
broken by direct M4 Max evidence and readiness to implement without new hardware assumptions.

| Rank | Candidate | Score (V×S) | Where it helps | Exact claim + evidence | Safety notes / next probe |
|---:|---|---:|---|---|---|
| **1** | **Metal 4 host submission stack:** `MTL4CommandQueue` + reusable `MTL4CommandAllocator`/`MTL4CommandBuffer` + pre-populated `MTL4ArgumentTable` + queue-attached `MTLResidencySet` + explicit stage barriers + pipelined ring of 2–3 command buffers | **20** (5×4) | Decode/launch, CPU encode overhead, tail latency | Apple docs claim lower CPU runtime/memory overhead and argument-table savings `[S]`. tmc M4 Max: sync decode step p50 337.4→206.1 µs, p99 596.6→348.8 µs, encode 74.2→51.2 µs; pipelined 72.7→71.5 µs; flat allocator over 200 resets `[S]` third-party. Jirák M4 Max 31% hybrid win `[S]`. MTL4 without residency silently no-ops `[M]` (GPU.md). | Start from existing `objc2-metal` probe (`GPU-11`) and add residency + arg tables + explicit barriers; keep `MTL4Compiler` singleton per device; measure component ablations (argtable-only, residency-only, ring-only) with paired runs under `probes/harness`. Expect gain mainly on small-op/dispatch-heavy decode steps, near-zero on big GEMM prefill. Always fall back to Metal 3 path if `supportsFamily(.metal4)` false. |
| **2** | **Exactness compiler configuration:** `MTLCompileOptions.mathMode = .safe`, `mathFloatingPointFunctions = .precise`, `-ffp-contract=off` or `#pragma METAL fp contract(off)`, explicit `languageVersion = .version4_0`, verify AIR; optional `preserveInvariance` | **20** (4×5) | Determinism / L1 exactness gate; avoids silent fast-math drift | MSL 4.1 §1.6.3: defaults fast/fast; safe still contracts; pragma disables contraction. M4 wgpu: precise +14%, safe +48%, safe+precise 6.95 vs 4.31 ms `[S]`. M4 Max ocannl: pragma flips fused to two roundings; matmul cost 1.02×, ALU chain 1.69× `[S]`. `languageVersion` default trap: llama.cpp #27461, LM Studio #2040 `[S]`. | Zero new driver risk; cost is compile-time selection and planned slower exact kernels. Compile exact-mode kernel set with contract off + safe/precise and compare bitwise against CPU twins before trusting any Metal 4/MPP path for L1. Note explicit `fma()` stays fused; transcendental ULP bounds still apply. Keep FAST mode as separate compiled plan with measured cost. |
| **3** | **MPP `matmul2d` + `cooperative_tensor` epilogue fusion** (bias/activation/residual in-register) and **cooperative-tensor inputs for dequant/fusion** (OS 26.3+) | **12** (4×3) | Prefill/batched GEMM (M ≳ 128–400; not M=1 decode) | Rigel M4 Max: MPP 1.05–1.21× over tuned simdgroup; epilogue fusion +12.9% (1024³) / +6.5% (2048³); cooperative destination matches host-bound for bare GEMM; fp16 peak 14.8 TF `[S]`. Our GPU-04 `[M]`: 13.93 TF at 1024³. Tungsten M5 crossover M≈400 (M4 likely needs testing; M4 has no NAX) `[S]`. Apple MPP guide tactic: static extents + alignment function constants + Morton order + periodic K barriers; OS 26.3 cooperative inputs `[S]` Tech Talk #111432. | Medium risk: MPP accumulation order is not specified as L1; must pass bitwise tests before exact mode, else classify L4/temporary. Do not try scalar FlashAttention on M4 (Rigel 9× slower); keep decomposed attention with simdgroup/MPP GEMMs. Probe M=1..1024 on our actual projection shapes, bf16/fp16 first, before adopting. |
| **4** | **Native `bfloat` path:** `bfloat`, `simdgroup_bfloat8x8`, MPP bfloat tensors (OS 26.1+) | **12** (4×3) | Correctness/compat for BF16 weights & activations (project has BF16 artifacts); possible memory-footprint win; no evidence of faster throughput on M4 | Compile-verified locally under MSL 4.0 (`bfloat` scalar, `simdgroup_bfloat8x8`, bfloat MPP, `__HAVE_BFLOAT__==1`) `[S]`. MSL 4.1 §2.4/§7.2.1 and feature tables list Apple6+ bfloat; Tech Talk: bfloat tensors added 26.1 `[S]`. exo #1766 shows `bfloat16_t` wrong; llama.cpp logs `has bfloat = true` on M4 `[S]`. Runtime on M4 Max `[unverified]`. | Re-probe immediately with a tiny kernel: bf16 8×8 matmul correctness vs fp32 reference, throughput vs fp16, and MPP bf16 peak. Correct the GPU-03 report in a future packet (do not edit frozen probe results). If throughput equals fp16 (~15 TF), bfloat is still a precision/range win, not a speed win. |
| **5** | **Cold-start pipeline cache:** `MTL4PipelineDataSetSerializer` + `MTL4Archive` (or legacy `MTLBinaryArchive`) + shared async `MTL4Compiler` with explicit `languageVersion`; shape/alignment specialization via function constants | **12** (3×4) | Cold-start/launch (first token after process start) | tmc M4 Max: 16 fresh-process pipeline loads 1.377 s → 9.11 ms legacy / 2.39 ms Metal 4 (151×/184.6×); fresh-process total 103–107 ms vs ~1.5 s equivalent; 16/16 bit-identical; 228 KiB archive `[S]`. Apple WWDC25 254: archive misses on OS/GPU mismatch require fallback `[S]`. | Low risk if archive is optional (cache key = GPU name + macOS build + shader hash + constants; strict lookup fails → compile). Avoid concurrent capture into one serializer (Apple forum crash); serialize single-threaded or one compiler+serializer per thread and wait for tasks; one compiler per device on macOS 26.5 (Mesa). Measure cold process with our actual kernel count. |
| **6** | **MTLIOCommandQueue batched weight loading** (+ optional overlapped prefetch ring only if model > RAM) | **12** (3×4) | Cold-start weight load; out-of-core memory cap | M4 Max tmc: batched 16 concurrent loads 23.67 GiB/s vs 4.16–7.61 GiB/s POSIX paths (5.7×/3.1×), exact CRC `[S]`; LZ4 ring 2.72× wall and 5.9× less GPU idle, 8× resident-weight cut, bit-identical `[S]`; compressed single-stream only 1.16 GiB/s LZ4 / 0.55 LZFSE, so skip compression when weights fit in RAM `[S]`. Apple WWDC22 10104 API semantics, shared-event sync, priority/cancel `[S]`. | Very safe for batched uncompressed loads (documented API since Metal 3, available Apple2+). For ring, bound `maxCommandsInFlight` and scratch memory; verify contiguous/streaming path and that load-to-buffer writes are visible to compute via shared event. Test cold OS page cache, not just warm, and compare with mmap+newBufferWithBytesNoCopy (zero-copy) if loader can map page-aligned files. |
| **7** | **Instrumentation: `MTL4CounterHeap` timestamps (relaxed by default, precise in probe) + `MTL4CommitFeedback` for fault/time** | **12** (3×4) | Determinism/measurement enabler; catches GPU errors without polling; guards optimization claims | Apple docs/headers: granularity tradeoff (relaxed may group at encoder boundaries; precise may split/cost) `[S]`. M4 Max tmc precise sample overhead +4.121 µs/sample `[S]`. wgpu #9414: legacy MTLCounterSampleBuffer zeros/race on macOS 26; resolve after completion or use MTL4 counter heap `[S]`. CommitFeedback gives error + host GPUStartTime/GPUEndTime `[S]`. | Probe-only or debug build; never hot path precise stamps. Use shared event + CPU resolve (simple) or GPU resolve with blit-stage barrier; do not use legacy counter sample buffers on macOS 26 without validation. Feedback handler adds tiny overhead; error latch is useful for long generations. |
| **8** | **Placement heap + aliasing/purgeable backing for KV cache and scratch** | **8** (2×4) | Memory footprint, allocator latency if dynamic blocks on decode path | Local headers: placement offsets, implicit alias on overlap, `makeAliasable` irreversible, heaps untracked by default `[S]`. tmc M4 Max: 2.06 vs 27.59 µs per 256 KiB alloc (13.38×), alias/purgeable/offset verified `[S]`. | Only worth it if we allocate/free per token (paged KV growth). Preallocate + reuse otherwise. Keep one bounded residency set; avoid MLX #3539 residency churn. Explicit fences around alias reuse; never alias live weights. |
| **9** | **Zero-copy `MTLTensor`/buffer views + CoreML ML encoder path** (`MTLBuffer.makeTensor`, `MTLTextureViewPool` buffer views, `.mtlpackage` ML passes) | **8** (2×4) | Avoid copies; optional CoreML/ANE block interop | `makeTensor` shares buffer; ML usage offset=0 & 64B stride alignment; tmc M4 Max standalone & buffer-backed tensors verified; ML encoder parity good but 0.75 s compile and 2-3× slower than compute for tiny MLP `[S]`. Feature table: ML encoding Metal 4 Apple7+, so M4 supported. System picks GPU/ANE automatically `[S]`. | Zero-copy buffer views safe with alignment rules; use for feeding MPP/ML tensors without host copy. CoreML ML encoder not promising for custom kernels; only evaluate if a CoreML block (e.g. embedding/ANE-friendly net) is already part of design. |
| **10** | **Exploratory quantized MPP rows: `int4b_format`/`uint4b_format` right operand on OS 26.4+, cooperative dequant inputs** | **6** (3×2) | Decode weight bandwidth / prefill memory footprint if BF16/FP16 weights replaced by int4 | Local compile accepted `half × int4b_format → float` MPP kernel `[S]`; MPP table supports half/bfloat/char × int4b/uint4b `[S]`; OS 26.4 formatting/tensor-limit rules `[S]`. No M4 runtime data `[unverified]`; M4 has no extra matrix lanes (Rigel) so unpack overhead may erase gains; next-gen M5/M6 show 2× from 8-bit lanes only `[S]`. | Only if quantized model weights are in scope; requires strict checksum vs fp32 and alignment 128B offsets/32-element blocks. Start with a standalone decode GEMV (M=1) and prefill probe; measure both throughput and accuracy/perplexity. Keep as research, not exact mode. |

### Honorable mentions / conclusions on remaining topics

- **Multiple compute queues / async blit-compute overlap:** potential but no M4 Max LLM measurement found; intra-encoder
  independent dispatches already overlap 7× on M4 Max (tmc), and IO↔compute overlap is proven (tmc ring). Start
  with one queue and explicit barriers; add a second queue only after reading counters (probe-safe, short runs).
- **Sparse placement buffers/textures:** Metal 4 feature (Apple8+) exists on M4, but tile mapping complexity,
  `MTLStageResourceState` barriers and no LLM evidence put it below placement-heap streaming. Park.
- **MTLTextureViewPool:** low LLM relevance (we do not use textures); only for buffer-as-texture views/IOSurface.
- **Dynamic libraries / static IR linking / binary function linking:** cold-start and modularity features; no
  runtime gain evidence; binary linking cannot inline, so prefer static linking/archives. Use only if compile
  times dominate after archives.
- **Metal 4.1 / NAX tuning (M5+):** not this machine. Note for future: M5 neural accelerators ~2× (or up to 4×)
  M4 matrix throughput and MLX/llama.cpp gates on Apple10; code should feature-detect `supportsFamily(.apple10)`
  (or MTLGPUFamilyMetal4 plus tensor capability probe) and not assume MPP is accelerated on M4.
- **Legacy `MTLCounterSampleBuffer`:** broken/incomplete on macOS 26 per wgpu #9414; use `MTL4CounterHeap`.
- **`simdgroup_async_copy`:** dead/undocumented, removed in Metal 4; do not attempt.
- **`simdgroup_matrix` 16×16:** not public MSL in 4.0/4.1; an undocumented AIR intrinsic on M5+ per Mojo; do not plan around it on M4.

---

## 5. Suggested probes (future, not run here; short runs only)

1. **P-WEB-1 — bfloat/int4b compile-and-run gate:** tiny MSL kernels `simdgroup_bfloat8x8` (bf16×bf16→fp32)
   and MPP `matmul2d` bf16×bf16→fp32; correctness against fp32 CPU ref, then 1024³/2048³ throughput vs fp16.
   Also compile-only check int4b MPP on macOS 26.5.2, then one tiny runtime cell. This resolves the biggest
   known gap in GPU-03/04.
2. **P-WEB-2 — Metal 4 submission ablation:** same decode-step kernels under (a) Metal 3 per-dispatch binding,
   (b) Metal 4 with argtable only, (c) + queue residency set, (d) + allocator ring depth 1/3, with shared event
   wait; paired alternating runs; also test one shared `MTL4Compiler` vs multiple (expect crash on macOS 26.5).
3. **P-WEB-3 — exactness matrix:** one multiply-add chain and one softmax-like kernel compiled under fast,
   relaxed, safe, safe+precise, safe+precise+contract-off; dump AIR flags, compare bits vs CPU twin, and measure
   GPU time to quantify exact-mode overhead on our actual shapes.
4. **P-WEB-4 — archive cold start:** build `MTL4Archive` for our kernel set, measure fresh-process cold compile
   vs archive load + GPU dispatch with strict miss handling; ensure single-threaded capture and wait-for-tasks.
5. **P-WEB-5 — load path:** compare batched `MTLIOCommandQueue` vs mmap+`newBufferWithBytesNoCopy` (page-aligned)
   vs existing loader under cold OS cache for actual weight files; measure CPU-ready-to-first-token.
6. **P-WEB-6 — timestamps:** validate MTL4CounterHeap precise/relaxed spans on M4 Max and confirm no zeros;
   never use `MTLCounterSampleBuffer` on macOS 26 unvalidated.

---

## 6. Source list (all URLs used)

**Apple primary**
- MSL 4.1 Spec (2026-06-04): https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
- Metal Feature Set Tables (2026-10-23): https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
- MPP Programming Guide (2026-03-16): https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf
- What's New in Metal: https://developer.apple.com/metal/whats-new/ · WWDC26 guide: https://developer.apple.com/wwdc26/guides/metal/
- WWDC25 205 Discover Metal 4: https://developer.apple.com/videos/play/wwdc2025/205/
- WWDC25 262 Combine Metal 4 machine learning and graphics: https://developer.apple.com/videos/play/wwdc2025/262/
- WWDC25 254 Explore Metal 4 games: https://developer.apple.com/videos/play/wwdc2025/254/
- WWDC26 330 Optimize custom ML operations with Metal tensors: https://developer.apple.com/videos/play/wwdc2026/330/
- Tech Talk 111432 Accelerate ML workloads with M5 and A19 GPUs: https://developer.apple.com/videos/play/tech-talks/111432/
- WWDC22 10104 Load resources faster with Metal 3: https://developer.apple.com/videos/play/wwdc2022/10104/
- Understanding the Metal 4 core API: https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api
- Using the Metal 4 compilation API: https://developer.apple.com/documentation/metal/using-the-metal-4-compilation-api
- Machine learning passes: https://developer.apple.com/documentation/metal/machine-learning-passes
- Running a machine learning model on the GPU timeline: https://developer.apple.com/documentation/metal/running-a-machine-learning-model-on-the-gpu-timeline
- MTL4MachineLearningCommandEncoder: https://developer.apple.com/documentation/metal/mtl4machinelearningcommandencoder
- MTL4ArgumentTable: https://developer.apple.com/documentation/metal/mtl4argumenttable
- MTLResidencySet: https://developer.apple.com/documentation/metal/mtlresidencyset
- MTL4CommandQueue: https://developer.apple.com/documentation/metal/mtl4commandqueue
- MTL4CommitFeedback: https://developer.apple.com/documentation/metal/mtl4commitfeedback
- MTL4CounterHeap: https://developer.apple.com/documentation/metal/mtl4counterheap
- MTLTextureViewPool: https://developer.apple.com/documentation/metal/mtltextureviewpool
- Loading textures and models using fast resource loading: https://developer.apple.com/documentation/metal/loading-textures-and-models-using-metal-fast-resource-loading
- makeBuffer(bytesNoCopy:length:options:deallocator:): https://developer.apple.com/documentation/metal/mtldevice/makebuffer(bytesnocopy:length:options:deallocator:)
- makeTensor(descriptor:offset:): https://developer.apple.com/documentation/metal/mtlbuffer/maketensor(descriptor:offset:)
- Apple game-porting-toolkit skills: https://github.com/apple/game-porting-toolkit/blob/main/game-porting-skills/skills/creating-metal4-shader-pipelines/SKILL.md · https://github.com/apple/game-porting-toolkit/blob/main/game-porting-skills/skills/translating-to-metal4-api/SKILL.md · .../references/gpu-queries-and-capabilities.md

**Local SDK/toolchain (Xcode 26.6 / MacOSX.sdk / Metal toolchain 32023.883)**
- `Metal.framework/Headers/{MTLLibrary.h, MTL4CommitFeedback.h, MTL4Counters.h, MTL4CommandQueue.h, MTL4CommandBuffer.h, MTL4CommandEncoder.h, MTL4ComputeCommandEncoder.h, MTL4Compiler.h, MTL4Archive.h, MTL4PipelineDataSetSerializer.h, MTL4MachineLearningCommandEncoder.h, MTL4MachineLearningPipeline.h, MTL4ArgumentTable.h, MTLTensor.h, MTLResidencySet.h, MTLTextureViewPool.h, MTLHeap.h, MTLResource.h, MTLDevice.h, MTLIOCommandQueue.h, MTLIOCommandBuffer.h, MTL4LinkingDescriptor.h, MTL4SpecializedFunctionDescriptor.h}`
- `MetalPerformancePrimitives.framework/Headers/{MPPTensorOpsMatMul2d.h, __impl/MPPTensorOpsAvailability.h}`
- Metal toolchain includes: `metal_config` (lines 1337/1507/1686/1839 define `__HAVE_BFLOAT__` for 3.1/3.2/4.0 and `__HAVE_TENSOR__` for 4.0), `metal_simdgroup_matrix` (8×8 sizes, `simdgroup_bfloat8x8`), `metal_packed_numeric` (`int4b_format`, `uint4b_format`), `metal_cooperative_tensor`, `metal_tensor`.
- Local compile check artifact (temporary, not committed): `xcrun metal -std=metal4.0 -c bf2.metal -o bf2.air` rc=0; `bf2.metal` contained static_asserts for `__HAVE_BFLOAT__`/`__HAVE_TENSOR__`, bf16 simdgroup MMA, MPP bfloat matmul, and MPP `half × int4b_format → float` matmul.
- Existing measured facts: `probes/results/GPU.md` (GPU-03/04/05, `[M]`).

**Papers / community measurements**
- Rigel: https://arxiv.org/abs/2606.12765 (html: https://arxiv.org/html/2606.12765)
- Orion: https://arxiv.org/abs/2603.06728
- vllm-mlx: https://arxiv.org/html/2601.19139
- BaseRT: https://arxiv.org/abs/2607.00501
- tmc/apple M4 Max Metal examples: https://github.com/tmc/apple/tree/main/examples/metal (READMEs cited above)
- MLX: #2693 https://github.com/ml-explore/mlx/issues/2693 · #3534 https://github.com/ml-explore/mlx/issues/3534 · #3539 https://github.com/ml-explore/mlx/issues/3539 · #3586 https://github.com/ml-explore/mlx/issues/3586 · #4627 https://github.com/ml-explore/mlx/issues/4627 · #4712 https://github.com/ml-explore/mlx/pull/4712 · nax.h https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/steel/gemm/nax.h
- llama.cpp: PR #16634 https://github.com/ggml-org/llama.cpp/pull/16634 · PR #27461 https://github.com/ggml-org/llama.cpp/pull/27461 · ggml-metal-device.m https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-device.m
- LM Studio bug tracker #2040: https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2040
- exo #1766: https://github.com/exo-explore/exo/issues/1766
- wgpu: #10867 https://github.com/gfx-rs/wgpu/issues/10867 · #9414 https://github.com/gfx-rs/wgpu/issues/9414
- ocannl #1836: https://github.com/ahrefs/ocannl/issues/1836
- Praxis bindless-residency-cost (M4 Pro): https://github.com/gariasf/praxis/blob/main/docs/research/bindless-residency-cost.md
- Mesa KosmicKrisp workarounds: https://docs.mesa3d.org/drivers/kosmickrisp/workarounds.html
- Apple Developer Forums (Metal 4 serializer crash / feedback): https://developer.apple.com/forums/tags/graphics-and-games · https://developer.apple.com/forums/tags/metal?page=2 · repro https://github.com/Aeonitis/metal4-capture-race
- Tungsten M5 Max article: https://github.com/tungsten-lang/tungsten/blob/main/doc/articles/metal4-matmul2d-on-m5-max.md
- Jirák Metal 4 Mandelbrot (M4 Max): https://performance.jakubjirak.com/
- Percisely GEMM essay (simdgroup_async_copy): https://percisely.xyz/gemm
- metalworking glossary (simdgroup_async_copy removed): https://metalworking.vercel.app/glossary/metal/simdgroup-async-copy/
- modular Apple MMA (16×16 M5+ claim): https://github.com/modular/modular/blob/main/max/mojo/max/gpu/compute/arch/mma_apple.mojo
- external microbench controls/bugs: https://github.com/Aeonitis/metal4-capture-race · https://github.com/matthewgapp (wgpu timestamp control gist referenced in #9414)
