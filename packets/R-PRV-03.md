```text
id:         R-PRV-03
level:      L4
module:     ix-apple-private
status:     closed
owner:      —
depends:    —
produces:   Metal counter-set and AGXGPURawCounter capability report on M4 Max
acceptance: Public counterSets/sampling-point results; private framework inventory; sample-buffer enablement documented
branch:     pk/R-PRV-03
```

## Findings
- Public Metal on M4 Max advertises only one counter set: `timestamp` with `GPUTimestamp` (ns) [M].
- Only `supportsCounterSampling(.atStageBoundary)` is true; draw/dispatch/tile-dispatch/blit boundary sampling are all false [M].
- `MTLCounterSampleBufferDescriptor` with `timestamp`, 4 samples, `.shared` creates successfully; enable via `MTLCounterSampleBufferDescriptor` → `newCounterSampleBufferWithDescriptor:` → compute pass/encoder `sampleCountersInBuffer:...` → blit `resolveCounters:inRange:...` (public API, SDK headers) [M/S].
- No public per-kernel occupancy/stall/cache counters on M4 Max [M].
- Private `AGXGPURawCounter` exports 5 C++ symbols; strings show sources Firmware/RDE/BMPR_RDE/APS_USC, meta counters, shader-profiler and user-defined partition/select counters; driver plist `AGXMetalG16X/.../AGXMetalPerfCountersExternal.plist` has 3905 hashed `DeviceCounters` entries with Partition/Select/Flag [M].
- `GPURawCounter` has 6 ObjC classes and `GRCCopyAllCounterSourceGroup*`; read-only enumeration returned 0 source groups with error "Fail to instantiate AGXGPURawCounterSourceGroup" (unprivileged) [M].
- Details: `probes/results/PRV-03.md`; probes `probes/prv/metal_counters.swift`, `probes/prv/gpu_rawcounter_probe.m`; inventories `AGXGPURawCounter.txt`, `GPURawCounter.txt`, `GPUInfo.txt`.
