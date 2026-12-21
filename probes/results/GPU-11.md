# GAP-GPU-11 — objc2-metal Metal 4 coverage

Status: closed (coverage list + gaps + working probe on this M4 Max).
Date: 2026-12-21. Tags [M]/[S].

## Crate
- `objc2-metal` latest crates.io version **0.3.2** (repo `madsmtm/objc2`; licence `Zlib OR Apache-2.0 OR MIT`) [S crates.io]. Rust 1.97.0 builds it cleanly [M].
- Generated bindings cover all Metal 4 types; default Cargo features enable all MTL4 types (e.g. `MTL4CommandQueue`, `MTL4ArgumentTable`, `MTL4CommandBuffer`, `MTL4CommandAllocator`, `MTL4CommandEncoder`, `MTL4ComputeCommandEncoder`, `MTL4Compiler`, `MTL4ComputePipeline`, `MTL4Archive`, `MTL4BinaryFunction*`, `MTL4PipelineDataSetSerializer`, `MTLResidencySet`, `MTL4Counters`, `MTL4MachineLearningCommandEncoder/Pipeline`, render types); docs list ~81 distinct `MTL4*` names [S crate source/docs].
- Items are each opt-in feature flags (`MTL4CommandQueue` etc.) but all are in `default = [...]`; use explicit feature list if `default-features = false` [S Cargo.toml:415+].

## Runtime probe on this Mac (Apple M4 Max, macOS 26.5.2)
Scratch project depending on `objc2 0.6`, `objc2-foundation 0.3`, `objc2-metal 0.3.2` with explicit MTL4 features [M]:
```
device: Apple M4 Max
supportsFamily MTLGPUFamilyMetal4: true
newMTL4CommandQueue: some=true
newArgumentTableWithDescriptor_error: ok=true
newResidencySetWithDescriptor_error: ok=true
metal4 binary:
  queue+residency+argumenttable ok; allocator=true
  compute encoder: some=true
  metal4 probe done
```
The second probe also called `MTLResidencySetDescriptor.setInitialCapacity` (unsafe), `newBufferWithLength_options(4096, StorageModeShared)`, `rs.addAllocation`, `rs.commit`, `rs.requestResidency`, `q.addResidencySet`, `MTL4ArgumentTableDescriptor` setters (`maxBufferBindCount`, `maxTextureBindCount`, `initializeBindings`), `device.newCommandAllocatorWithDescriptor_error`, `device.newCommandBuffer`, `cb.beginCommandBufferWithAllocator`, `cb.computeCommandEncoder`, `enc.setArgumentTable(Some(&at))`, `endEncoding`, `endCommandBuffer` — compile + success [M]. It did not dispatch a compute pipeline (no kernel/pipeline test).

## Coverage by requirement
| Requirement | objc2-metal API present | Notes |
|---|---|---|
| **MTL4CommandQueue** | `ProtocolObject<dyn MTL4CommandQueue>`; `MTLDevice.newMTL4CommandQueue()` / `newMTL4CommandQueueWithDescriptor_error`; `MTL4CommandQueueDescriptor`, `MTL4CommitOptions`, `MTL4CommandQueueError`, `MTL4CommitFeedback`, commit feedback handler/queue on descriptor; methods `commit_count`, `commit_count_options`, `signalEvent_value`, `waitForEvent_value`, `signalDrawable`, `waitForDrawable`, `addResidencySet(s)`, `removeResidencySet(s)`, sparse texture/buffer mapping updates & copies, `setLabel` [S generated/MTL4CommandQueue.rs] | `commit_count`/bulk residency/mapping take `NonNull<NonNull<ProtocolObject>>` raw pointer arrays and are `unsafe`; caller must keep arrays alive |
| **Argument tables** | `MTL4ArgumentTable` + `MTL4ArgumentTableDescriptor` (`maxBufferBindCount`, `maxTextureBindCount`, `maxSamplerStateBindCount`, `initializeBindings`, `supportAttributeStrides`, `label`); `device.newArgumentTableWithDescriptor_error`; setters `setAddress_atIndex`, `setAddress_attributeStride_atIndex`, `setResource_atBufferIndex`, `setTexture_atIndex`, `setSamplerState_atIndex` [S MTL4ArgumentTable.rs] | bindings use `MTLGPUAddress` / `MTLResourceID` (NewType over raw u64/u32 wrappers), `bindingIndex` not bounds-checked (unsafe methods); no typed buffer-slice binding helper |
| **Residency sets** | `MTLResidencySet` + `MTLResidencySetDescriptor` (`initialCapacity`); `device.newResidencySetWithDescriptor_error`; `addAllocation`, `addAllocations_count`, `removeAllocation`, `removeAllocations_count`, `removeAllAllocations`, `containsAllocation`, `allAllocations`, `allocationCount`, `allocatedSize`, `commit`, `requestResidency`, `endResidency`; attached via `MTL4CommandQueue.addResidencySet(s)` and `MTL4CommandBuffer.useResidencySet(s)` [S MTLResidencySet.rs] | `initialCapacity` setter and bulk add/remove are `unsafe`; up to 32 residency sets per queue/command buffer (Apple docs) |
| **Binary archives** | `MTL4Archive` (create with `device.newArchiveWithURL_error`), methods `newComputePipelineStateWithDescriptor_error`, `newComputePipelineStateWithDescriptor_dynamicLinkingDescriptor_error`, `newRenderPipelineStateWithDescriptor_error`, `newBinaryFunctionWithDescriptor_error`; `MTL4BinaryFunction`, `MTL4BinaryFunctionDescriptor`, `MTL4BinaryFunctionOptions`; `MTL4Compiler` has `lookupArchives`/`setLookupArchives`, `newLibraryWithDescriptor_error`, `newComputePipelineStateWithDescriptor_compilerTaskOptions_error` (plus async completionHandler variants), `newBinaryFunctionWithDescriptor_compilerTaskOptions_error`; `MTL4LibraryDescriptor`/`MTL4LibraryFunctionDescriptor`; `MTL4PipelineDataSetSerializer` (`serializeAsArchiveAndFlushToURL_error`, `serializeAsPipelinesScriptWithError`) [S MTL4Archive.rs, MTL4Compiler.rs, MTL4PipelineDataSetSerializer.rs, MTLDevice.rs] | Both legacy `MTLBinaryArchive` (device.newBinaryArchiveWithDescriptor_error) and Metal 4 `MTL4Archive` exist; async compiler tasks (`MTL4CompilerTask`) exposed. No end-to-end archive creation/serialization tested here |
| **Command buffers/encoders** | `MTL4CommandBuffer`, `MTL4CommandAllocator` + `Descriptor`, `device.newCommandBuffer()`, `device.newCommandAllocatorWithDescriptor_error`; `beginCommandBufferWithAllocator(_options)`, `endCommandBuffer`, `computeCommandEncoder`, `machineLearningCommandEncoder`, `renderCommandEncoderWithDescriptor`; `MTL4ComputeCommandEncoder` (`setComputePipelineState`, `setArgumentTable`, `dispatchThreads_threadsPerThreadgroup`, dispatchThreadgroups variants, indirect command buffers, copies, `fillBuffer_range_value`, `writeTimestampWithGranularity_intoHeap_atIndex`, acceleration structure ops) [S files] | No `MTL4CommandBuffer::new` class method; allocate via device. No high-level safe abstraction over raw descriptor/dispatch calls |
| **Pipelines / ML / counters** | `MTL4ComputePipelineDescriptor`, `MTL4ComputePipelineState`, `MTL4PipelineDescriptor`, `MTL4RenderPipeline*`, `MTL4TileRenderPipelineDescriptor`, `MTL4MeshRenderPipelineDescriptor`, `MTL4MachineLearningCommandEncoder`, `MTL4MachineLearningPipelineDescriptor/State/Reflection`, `MTL4CounterHeap`, `MTL4TimestampHeapEntry`, `MTL4CommitFeedback` [S files] | ML command encoder present for future ANE/GPU ML; not exercised |

## Gaps / caveats
- Raw-pointer array APIs (`commit_count`, `addResidencySets_count`, `copy*Mappings...`) and raw handle types (`MTLGPUAddress`, `MTLResourceID`) shift safety to our wrapper; `ix-metal` should encapsulate them and document lifetimes.
- Availability is runtime: crate compiles all features regardless of OS; callers must gate on `supportsFamily(.Metal4)` / OS availability (our probe checked `supportsFamily(MTLGPUFamily::Metal4) == true` on M4 Max) [M/S].
- Some descriptor/init calls are `unsafe` even for benign setup (`MTLResidencySetDescriptor.setInitialCapacity`) — minor ergonomics.
- No Metal shader translation/compiler from source: `MTL4Compiler.newLibraryWithDescriptor_error` uses library descriptors; binary archive and pipeline dataset APIs exist, but no higher-level "compile MSL string" helper in the crate beyond Metal's `MTLLibrary` APIs.
- Coverage meets spec/02 ix-metal needs: device, residency set, zero-copy buffer creation (`newBufferWithBytesNoCopy` exists in MTLDevice), pipelines, binary archives, command buffers, GPU timestamps. No blocker found for Metal 4 command queue/argument table/residency set/archive usage from Rust.

## Links
- https://crates.io/crates/objc2-metal ; https://docs.rs/objc2-metal/latest/objc2_metal/ ; source cache `~/.cargo/registry/src/.../objc2-metal-0.3.2/src/generated/`
- Probe scratch: `/private/var/folders/p9/.../T/opencode/ix-gaps/gpu-probe/` (`src/main.rs`, `src/bin/metal4.rs`)
