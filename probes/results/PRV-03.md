# PRV-03 — AGXGPURawCounter / Metal counter sets

Machine: Mac16,6 Apple M4 Max, macOS 26.5.2 (25F84), Metal 4, Xcode 26.6 [M].
Probes: `probes/prv/metal_counters.swift` (public Metal API, allocation-only, no GPU work submitted),
`probes/prv/gpu_rawcounter_probe.m` (read-only `GRCCopyAllCounterSourceGroup`), plus read-only inventory
`probes/results/private/AGXGPURawCounter.txt`, `GPURawCounter.txt`, `GPUInfo.txt`.

The raw dumps are no longer in the repository: nothing in the engine used them. The programs in `probes/prv` write them again.

## Public Metal counter sets [M]
`MTLCreateSystemDefaultDevice()` → `Apple M4 Max`, registryID `4294968426`, supports Apple7/8/9 families.
- `device.counterSets` count = **1**:
  - set **`timestamp`**; counter **`GPUTimestamp`** — "A timestamp in nanoseconds on the GPU."
- `device.supportsCounterSampling`:
  - `.atStageBoundary` = **true**
  - `.atDrawBoundary` = false
  - `.atDispatchBoundary` = false
  - `.atTileDispatchBoundary` = false
  - `.atBlitBoundary` = false
- Common constants `MTLCommonCounterSet.timestamp`, `.stageUtilization`, `.statistic` exist in the SDK,
  but this device advertises only `timestamp` [M].
- `MTLCounterSampleBufferDescriptor` with `counterSet=timestamp`, `sampleCount=4`, `storageMode=.shared`
  → `makeCounterSampleBuffer` **succeeds** (`size=4`) [M]. No command buffer was encoded/submitted in this probe.
- Conclusion: public Metal on M4 Max exposes **no per-kernel occupancy/stall/cache-hit/statistic counter set**
  and no dispatch-boundary sampling — only stage-boundary GPU timestamps [M].

## Enabling sample buffers with public API [S SDK headers]
From `Metal.framework/Headers/MTLCounters.h`, `MTLDevice.h`, `MTLComputeCommandEncoder.h`,
`MTLComputePass.h`, `MTLBlitCommandEncoder.h`:
1. Create `MTLCounterSampleBufferDescriptor`; set `counterSet` (only `timestamp` here), `sampleCount`,
   `storageMode = .shared` (needed for CPU resolve) or `.private`, and `label`.
2. `id<MTLCounterSampleBuffer> buf = [device newCounterSampleBufferWithDescriptor:desc error:&err]`.
3. In a compute pass: set `MTLComputePassDescriptor.sampleBuffer = buf` and `sampleCount` (or call
   `[encoder sampleCountersInBuffer:buf atSampleIndex:i withBarrier:YES]` at stage boundaries).
4. After commit/completion, resolve with blit encoder `resolveCounters:inRange:destinationBuffer:destinationOffset:`
   into a `MTLBuffer`, or for `.shared` buffers call `[buf resolveCounterRange:NSRange]` to get `NSData`.
5. Only `.atStageBoundary` sampling is supported on this device; `withBarrier`/stage-boundary placement is the
   usable granularity. Per-dispatch/per-kernel timestamps can be bracketed around dispatches by sampling at
   stage boundaries, but that measures command-encoder stages, not hardware occupancy counters.

## Private counter frameworks
### AGXGPURawCounter [M]
- Exports: 5 C++ symbols only: `AGXGPURawCounter::createInstance(unsigned int)`, `destroyInstance()`,
  `instance()`, `sourceBufferMinSize()`, `sourceBufferSizeAlignment()`.
- Cstrings reveal the internal design:
  - Sources: **`Firmware`**, **`RDE`**, **`BMPR_RDE`**, **`APS_USC`** (selected by `gpu_gen` via
    `chipDispatchTableForSource`).
  - Meta counters that must be added before hardware counters: GPU cycles, timestamp, sample type,
    encoder ID, kick trace ID, kick slot index, `GRC_SOURCE_ID`, `GRC_SUB_SOURCE_ID`.
  - Shader profiler: `GBL_USC_PROFILE_DATA_00_USC_00`, `GRC_SHADER_PROFILER_DATA_00`, USC config overrides
    (`USCNumPerMGPU`, `USCMaskForMGPU`), user-defined counters require both `Partition` and `Select`.
  - Options: `Period`, `RingBufferSizeInKB`, `SourceBufferSizeInKB`, `BufferSizeInKB`, `ShaderProfiler`,
    `KickTimestamp`, `SWResetOnRead`, `DisableOverlap`, `LockGPUPerfState`, `DisableMCH`,
    `ReduceCDMCluster`, `SingleVDMChannel`.
  - Loads `AGXMetalPerfCountersExternal.plist` from the Metal driver bundle
    (`/System/Library/Extensions/%s.bundle`); reads `DeviceCounters`, `Partition`, `Select`, `Description`, `Flag`.
- On-disk driver plist:
  `/System/Library/Extensions/AGXMetalG16X.bundle/Contents/Resources/AGXMetalPerfCountersExternal.plist`
  has top-level `DeviceCounters` list of **3905** entries whose names are SHA-256-like hashes; each entry has
  `Partition`/`Select` (and sometimes `Flag`) but **no human-readable counter names** in the plist [M].

### GPURawCounter [M]
- 6 ObjC classes: `_GPURawCounterSourceGroup` (`name`, `sourceList`, `acceleratorPort`, `features`, `options`,
  `sampleMarker`, `startSampling`, `stopSampling`, `subDivideCounterList:withOptions:`),
  `_GPURawCounterSource` (`availableCounters`, `availableTriggers`, `requestCounters:firstErrorIndex:`,
  `setEnabled:`, `pollCountersAtBufferIndex:withBlock:`, `drainRingBufferAtIndex:dataSize:`, `ringBufferNum`,
  `postProcessRawData*`), `_GPURawCounter` (`name`, `description`, `counterValueType`),
  `GPURawCounterSelect`, `GPURawCounterSourceTriggerSelect`, `_GPURawCounterSourceTrigger`.
- C exports: `GRCCopyAllCounterSourceGroup`, `GRCCopyAllCounterSourceGroupWithError`,
  `GRCReleaseAllCounterSourceGroup`.
- Read-only enumeration probe with Metal device created:
  `GRCCopyAllCounterSourceGroupWithError` returned **0 source groups** and error
  `GPURawCounterErrorDomain Code=-1 "Fail to instantiate AGXGPURawCounterSourceGroup"`; stderr logged
  `Error, registring service 0x...!` [M]. So the private per-kernel counter source groups are not usable
  unprivileged on this machine/build (likely requires a privileged helper/entitlement or different service state);
  we did not attempt to bypass this or run sudo.

### GPUInfo [M]
- Only board/ROM/EFI version helpers and `gpustatistics_get_static_statistics` /
  `gpustatistics_get_dynamic_statistics`; no counter-set API.

## Tags
- [M] device counter-set enumeration, sampling-point support, sample-buffer creation, private framework
  exports/strings, GRCCopyAllCounterSourceGroup result, plist entry count on this machine.
- [S] Metal SDK headers for sample-buffer/resolve API names and semantics.

## Status
GAP-PRV-03 closed for the readable-counter question: public Metal gives only `timestamp`/`GPUTimestamp`
(stage-boundary sampling); private `AGXGPURawCounter`/`GPURawCounter` exposes the richer source/counter API
and 3905-entry counter table but source-group enumeration fails unprivileged (needs privileged/entitled access
to go further). Occupancy/stall/cache counters remain unavailable via public API on M4 Max.
