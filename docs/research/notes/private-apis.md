# Private Apple interfaces — read-only inventory (source family: private-apis)

Date: 2026-12-21. Machine: Mac16,6 M4 Max, macOS 26.5.2 (25F84), kernel xnu-12377.121.10~1/RELEASE_ARM64_T6041 [M: `sw_vers; uname -v`].
Scope: read-only. No sudo, no SIP change, no system setting touched, no kext loaded, no GPU/CPU benchmark run. Probes were tiny unprivileged user-space programs (IOReport enumeration + one 0.5 s sample, Metal device query, ObjC runtime method listing). Build artefacts and raw dumps live in the session scratchpad: `/private/tmp/claude-501/s/418748911588/scratchpad/prv/` (may be wiped; regenerate with the sources in `prv/src/`).

Tags: [M] measured here, [S] primary source read (URL or file:line), [E] estimate, [unverified] someone else's claim not checked.

---

## 0. TL;DR (what changes for the engine)

1. **Energy per token works without sudo on this OS** [M]. IOReport group `Energy Model` (driver AppleT6041PMGR, units mJ) has `GPU`, `GPU SRAM`, `ANE`, `DRAM`, `DCS`, `AMCC`, `CPU Energy`, per-cluster/per-core CPU channels; plus `GPU Energy` (nJ) from AGXAcceleratorG16X. A 0.5 s unprivileged delta returned non-zero GPU (4419 mJ), DRAM (569 mJ), DCS (1016 mJ), AMCC (1005 mJ) [M: `prv/ioreport_sample_500ms.tsv`].
2. **That breaks on macOS 27**: PMGR `Energy Model` accumulators freeze for unentitled callers (needs `com.apple.private.pmgr.nrg.reporting`; root does not help); only AGX `GPU Energy` stays live; workaround is undocumented AppleCLPC report IDs [S: macmon readme.md:242-248, macpow README.md:204-218]. **Do not upgrade the bench machine to macOS 27 mid-project** without re-validating ix-monitor.
3. **DRAM bandwidth: byte-exact AMC counters are NOT readable unprivileged on M4 Max** [M: `IOReportCreateSubscription` on group `AMC Stats` (191 channels, AppleT6041MemCacheController, unit B) returns NULL]. What works is the PMP `DCS BW` histogram family (`AMCC RD/WR/RD+WR`): 32 bins of **32 GB/s width** (32..1024 GB/s) [M]. Coarse: ±16 GB/s quantisation per sample, bucket 0 is an underflow bin [S: metaspartan/mactop internal/app/ioreport.m:1080-1088; mactop README.md:727]. Per-agent `AGX RD/WR` histograms (AF BW and DCS BW) are 1 GB/s bins topping out at 32 GB/s [M] — they saturate far below decode bandwidth; meaning per-port vs total is unknown.
4. **Public Metal counters on M4 Max = timestamps only, stage-boundary only** [M]: `device.counterSets` = [`timestamp`: `GPUTimestamp`]; `supportsCounterSampling`: atStageBoundary=true, atDrawBoundary/atDispatchBoundary/atTileDispatchBoundary/atBlitBoundary=false. **No per-dispatch timestamps** → per-kernel timing requires one compute encoder (or command buffer) per measured kernel, which perturbs fusion.
5. **Private raw GPU counters exist but are gated** [M]: `GRCCopyAllCounterSourceGroup()` (GPURawCounter.framework) logs "Fail to instantiate AGXGPURawCounterSourceGroup" and returns an empty array for an unentitled process. Counter catalogue on disk: `/System/Library/Extensions/AGXMetalG16X.bundle/Contents/Resources/AGXMetalPerfCountersExternal.plist` — 3905 counters, names are **SHA-256 hashes**, 41 partitions, fields {Partition, Select, Flag} [M]. Names are not recoverable from the plist alone. Practical path = Xcode Instruments / Metal System Trace (Apple-signed, entitled).
6. **G16 ISA**: no public disassembler. dougallj/applegpu is G13-only [S]; Asahi lists GPU for M4 Pro/Max (T604x) as TBA [S]. Local toolchain: `metal-arch` prints `applegpu_g16s` for this GPU; `applegpu-nt -archs` lists g9..g18 targets [M]; AGXCompilerCore exports `AIRNTEmitAssembly` and contains the format string "------ Start USC %s shader %u (compiler assembly) -------" [M] — a lead for getting Apple's own assembly text, untested.
7. **Memory facts from Metal** [M]: `recommendedMaxWorkingSetSize` = 55,662,788,608 B (= 0.81 × 64 GiB, i.e. 51.84 GiB), `maxThreadgroupMemoryLength` = 32,768 B, `supportsFamily(.apple9)` = true, Metal4 family (rawValue 5002) = true.
8. **ANE** [M: ioreg ane0 DeviceProperties]: 16 cores, arch string `h16g`, ANEVersion 208, minor 17, board type 272; compatible `ane,t8020`. Kexts present include AppleT6041ANEHAL, AppleH16ANEInterface [M: `ls /System/Library/Extensions`].

---

## 1. GAP-PRV-01 — inventory of private frameworks

Method [M]: binaries are not on disk (they live in the dyld shared cache under `/System/Volumes/Preboot/Cryptexes/OS/System/Library/dyld/dyld_shared_cache_arm64e*`). `/usr/bin/dyld_info -exports|-dependents <framework path>` reads them from the cache directly (no extraction). `dyld_info -objc` returns nothing for cache images, so ObjC class/method lists were taken from the live runtime: a Swift probe `dlopen`s the framework and calls `class_copyMethodList` (no method invoked other than class-level getters on `_ANEDeviceInfo`). ipsw / class-dump are not installed.

Raw dumps: `prv/{ANE,ANEC,ANES,ESP,AGXRC,GRC,IOGPU,IOR}.exports.txt`, `prv/probe_out.txt`.

| Image | Path | Exports [M] | Notes [M] |
|---|---|---|---|
| AppleNeuralEngine | /System/Library/PrivateFrameworks/AppleNeuralEngine.framework | 135 lines; 31 ObjC classes | links MIL, ANECompiler, ANEServices, IOSurface, PowerLog(weak) |
| ANECompiler | …/ANECompiler.framework | 139 | C API: `ANECCompile`, `ANECCompileJIT`, `ANECCompileOffline/Online`, `ANECValidate*`, layer descs incl. `ANECMatrixMultLayerDesc`, `ANECSDPALayerDesc`, `ANECGatherLayerDesc`, `ANECTopKLayerDesc`, `ANECSoftmax`, `ANECLayerNorm`, `ANECSort`, `ANECRingBufferWriterLayerDesc`, `ANECGetMutableWeight*` |
| ANEServices | …/ANEServices.framework | 324 | `ANEServicesDeviceOpen`, `ANEServicesProgramChainingPrepare`, `ANEServicesProgramCancelAllRequests` |
| Espresso | …/Espresso.framework | 6577; **292 `_e5rt_*`** C symbols | e5rt has `e5rt_buffer_object_create_from_mtlbuffer`, `…_from_iosurface`, `e5rt_async_event_create_from_iosurface_shared_event`, `e5rt_ane_memory_provider_create` → MTLBuffer/IOSurface/shared-event interop surface exists |
| AGXGPURawCounter | …/AGXGPURawCounter.framework | 5 C++ symbols: `AGXGPURawCounter::createInstance(unsigned)`, `destroyInstance`, `instance`, `sourceBufferMinSize`, `sourceBufferSizeAlignment` | links IOGPU, IOKit |
| GPURawCounter | …/GPURawCounter.framework | 32 | `GRCCopyAllCounterSourceGroup[WithError]`, `GRCReleaseAllCounterSourceGroup`; classes `_GPURawCounterSourceGroup`, `_GPURawCounterSource`, `_GPURawCounter`, `GPURawCounterSelect`, `…TriggerSelect` |
| AGXGPURawCounterBundle | /System/Library/Extensions/AGXGPURawCounterBundle.bundle | cstrings: `SupportOption_ShaderProfiler`, `SupportOption_KickTimestamp`, `SupportOption_SWResetOnRead` | the plugin that fails to instantiate unentitled |
| IOGPU | …/IOGPU.framework | 377 | ObjC: `IOGPUMetal4CommandQueue/Buffer/ComputeCommandEncoder`, `IOGPUMetal4MachineLearningCommandEncoder`, `IOGPUMetalResidencySet`, `IOGPUMemoryInfo`; C: `IOGPUDeviceGetMemoryData`, `IOGPUDeviceGetSharedMemorySize`, `IOGPUResourceGetResidentDataSize`, `IOGPUCommandQueueSetPriorityAndBackground` |
| IOReport | **/usr/lib/libIOReport.dylib** (there is NO IOReport.framework in PrivateFrameworks) | 64 C functions (`IOReportCopyAllChannels`, `IOReportCopyChannelsInGroup`, `IOReportCreateSubscription`, `IOReportCreateSamples`, `IOReportCreateSamplesDelta`, `IOReportSimpleGetIntegerValue`, `IOReportStateGet{Count,NameForIndex,Residency}`, `IOReportHistogram*`, `IOReportChannelGet{Group,SubGroup,ChannelName,UnitLabel,Format,DriverName}`) | depends only on libSystem, CoreFoundation, IOKit |
| AGXCompilerCore | …/AGXCompilerCore.framework | `AIRNT*` incl. `AIRNTEmitAssembly`, `AIRNTGetSupportedArchs` | cstrings "g16p-a0", "g16p-b0", "g16g-a0", "g16s", "compute_control_flow_predicate_g16p_*" |
| AGXMetalG16X | /System/Library/Extensions/AGXMetalG16X.bundle | (user-space Metal driver for this GPU; AGXAcceleratorG16X IOClass) | private selectors `-[AGXG16XFamilyCommandBuffer sampledComputeCommandEncoderWithConfig:programInfoBuffer:capacity:]`, `encodeCacheHintFinalize:resourceGroups:count:`; Resources: `AGXMetalPerfCountersExternal.plist` (370 KB), `tensor.metallib` (1.0 MB), `metal_rt.metallib` |

Other relevant private frameworks present [M: `ls /System/Library/PrivateFrameworks`]: ANEClientSignals, MilAneflow, MIL (linked), ParavirtualizedANE, DANECPWrapper, CoreMLOdie, GPUCompiler, GPUInfo, GPUToolsCapture/Replay/Diagnostics/Transport/DeviceServices, MetalTools, MetalSerializer, kperf, kperfdata, perfdata, PerformanceTrace, PerfPowerServicesReader.

### 1.1 Key ObjC APIs (AppleNeuralEngine) [M: prv/probe_out.txt]
- `_ANEInMemoryModelDescriptor +modelWithMILText:weights:optionsPlist:` and `+modelWithNetworkDescription:weights:optionsPlist:` → compile from in-memory MIL text, no .mlmodelc on disk. `_ANEInMemoryModel -compileWithQoS:options:error:`, `-loadWithQoS:options:error:`, `-evaluateWithQoS:options:request:error:`, `-perfStatsMask/-setPerfStatsMask:`.
- `_ANEClient` (50 methods): `+sharedConnection`, `+sharedPrivateConnection`, `-initWithRestrictedAccessAllowed:`, `-evaluateWithModel:options:request:qos:error:`, `-doEvaluateDirectWithModel:…`, `-evaluateRealTimeWithModel:…`, `-beginRealTimeTask/-endRealTimeTask`, `-prepareChainingWithModel:…`, `-mapIOSurfacesWithModel:request:cacheInference:error:`.
- `_ANERequest +requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:transactionHandle:` → weightsBuffer + shared events in the request.
- `_ANEChainingRequest` with `loopbackInputSymbolIndex/loopbackOutputSymbolIndex`, `fwEnqueueDelay`, `memoryPoolId` → firmware-side chaining/loopback of a program onto itself (relevant to looped layers, untested).
- `_ANEPerformanceStats -hwExecutionTime`, `-performanceCounters`, `+statsWithHardwareExecutionNS:` → per-request HW execution time is exposed.
- `_ANEDeviceInfo +numANECores +aneArchitectureType +aneSubType…`.
- Entitlement strings in AppleNeuralEngine [M: `dyld_info -section __TEXT __cstring`]: `com.apple.aned.private.allow`, `com.apple.ANECompilerService.allow`, `com.apple.aned.private.adapterWeight.allow`, `com.apple.ane.memoryUnwiringOptOutAccess.allow`, and the messages "%@: requires restricted access connection and (%@) entitlement" / "Realtime priority requires restricted access connection and (%@) entitlement". So realtime ANE queues and some features are entitlement-gated; whether plain `_ANEClient` compile/eval works unentitled was **not tested here** (community projects maderix/ANE etc. claim it does — [unverified], belongs to the ANE source family).

---

## 2. GAP-PRV-02 — IOReport channels on M4 Max / macOS 26.5.2

Enumeration [M]: `IOReportCopyAllChannels(0,0)` unprivileged → **10,674 channels**; `IOReportCreateSubscription` on all of them succeeded; `IOReportCreateSamples` returned 10,477 channels. Full list: `prv/ioreport_channels.tsv` (group, subgroup, name, unit, format, driver). Top groups by count: Interrupt Statistics 1315, SoC Stats 1004, PMP 539, ANS2 421, MTP 331, **Energy Model 328**, **GPU Stats 242**, **AMC Stats 191**, **CPU Stats 122**, GPU UT AggD Stats 80, Bandwidth 10 (PCIe only).

### 2.1 Inference-relevant channels and access (unprivileged, this OS)

| Group / subgroup | Channels | Unit / fmt | Driver | Unprivileged? |
|---|---|---|---|---|
| Energy Model | `GPU`, `GPU SRAM`, `ANE`, `DRAM`, `DCS`, `AMCC`, `AFR`, `ISP`, `AVE`, `MSR`, `DISP`, `DISPEXT`, `CPU Energy`, `EACC_CPU`, `PACC0_CPU`, `PACC1_CPU`, per-core `PACC{0,1}_CPU{0..5}`, `EACC_CPU{0..3}`, `*_SRAM`, ~280 `[EP]CPU*DTL*` | mJ, simple (fmt 1) | AppleT6041PMGR | **yes, live** [M] (macOS 27: frozen [S macpow]) |
| Energy Model | `GPU Energy` | nJ | AGXAcceleratorG16X | yes, live [M] (stays live on 27 [S macpow README.md:206]) |
| GPU Stats / GPU Performance States | `GPUPH` (states OFF, P1..P15) | 24 MHz ticks, state (fmt 2) | AGXAcceleratorG16X | yes; sample showed 100% residency in P15 (other agents loading GPU) [M] |
| GPU Stats / CLTM-induced GPU Performance States | `GPU_CLTM` | ticks, state | AGX | yes (thermal clamp detector) |
| GPU Stats / GPU Throttler Counters | `Throttle Counter HWPI/DPE/Misc/IVDM/Total`, `IVDM: Min Active/Max Throttle Percent` | simple | AGX | yes |
| GPU Stats / Power Controller, Discrete Power Zone Residency, PPM Target as % of Max GPU Power, UT Engagement centi-% Histogram | | | AGX | yes |
| GPU Stats / UMA Pool Memory Usage, UMA Allocation Size Stats | | | AGX | yes |
| GPU Stats (ioreg legend) / Temperature | `Tg{1,5,7,…,61}a Latest/Sum/Count/Min/Max` | | AGX | listed in ioreg legend [M] |
| CPU Stats / CPU Core Performance States | `ECPU0{0..3}0`, `PCPU0{0..5}0`, `PCPU1{0..5}0` | ticks, state | AppleT6041PMGR | yes |
| PMP / DCS BW | `AMCC RD`, `AMCC WR`, `AMCC RD+WR` | state histogram, 32 bins "32GB/s".."1024GB/s" | RTBuddyIOReportingEndpoint | **yes** [M] |
| PMP / DCS BW, AF BW | `AGX RD/WR/RD+WR`, `PACC0/1 …`, `EACC0 …` | 32 bins "1GB/s".."32GB/s" | RTBuddy | yes; saturates at 32 GB/s [M] |
| PMP / SOC-NI Util BW | `SOC-NI4 ANE UP`, `SOC-NI5 ANEXL U`, `SOC-NI0 ALL` … | histogram | RTBuddy | yes |
| PMP / Energy | `AGX` (2..64 W bins), `AGX AFR`, `PACC0/1`, `EACC0` (+SRAM) | watt histograms | RTBuddy | yes |
| **AMC Stats / Perf Counters** | `GFX DCS RD/WR`, `GFX AF RD/WR`, `ANE DCS RD/WR`, `ANEXL …`, `PCPU0/1 …`, `ECPU0 …`, `FABRIC RD/WR`, `AFI …` | **bytes**, simple | AppleT6041MemCacheController | **NO**: subscription returns NULL [M] |
| Events (PMGR) | `ANE_THROTTLE_{ADCLK,DITHER,PPT,EXT}_*TRIG` | ticks | AppleT6041PMGR | listed [M] |

Notes:
- The DCS BW histogram residency counts in a 0.5 s window summed to ~2336 per channel [M] → the PMP firmware bins at roughly 4–5 kHz (≈0.2 ms per sample) [E from counts]. Average GB/s = Σ(bin centre × count)/Σcount, treating bucket 0 as 0 [S mactop ioreport.m:1080-1088]. With 32 GB/s bins the resolution is poor at low load but adequate to see whether decode sits near the ~400–546 GB/s ceiling [E].
- mactop documents the same split [S: https://github.com/metaspartan/mactop README.md:727]: "AMC DCS byte counters (M1–M4), PMP DCS BW / AMCC histograms (M4 Pro/Max…); AMC Stats does not yield DCS byte deltas on those chips". Our [M] shows the stronger form: AMC subscription fails outright when subscribed alone. (When AMC was merged with other groups, the subscription succeeded but AMC channels were silently dropped [M] — a trap, see §6.)
- `Bandwidth` group only has PCIe/Thunderbolt ports [M] — not DRAM.

### 2.2 Tool survey (which channels they read, sudo)
- **vladkens/macmon** (Rust) [S: https://github.com/vladkens/macmon src/metrics.rs:840-945, readme.md:12,242-248, changelog.md:136-144, docs/clpc-discovery.md]. Reads `CPU Stats/CPU Core Performance States`, `GPU Stats/GPU Performance States` (`GPUPH`), `Energy Model` (`GPU Energy`, `*CPU Energy`, `ANE*`, `DRAM*`, `DCS*`, `GPU SRAM`), PMP CPU/ANE/mem fallbacks, and AppleCLPC opaque energy report IDs. Sudoless. On macOS 27 Energy Model needs `com.apple.private.pmgr.nrg.reporting`, sudo does not help; v0.9.0 restored readings via CLPC IDs. CLPC IDs are `(table_index<<32)|low_id`; across all 16 indexed macOS 26 images through 26.6.2 no selected ID changed; 26→27 GPU index 24→25, ANE 23→24 [S clpc-discovery.md "Established results"].
- **context-labs/mactop → moved to metaspartan/mactop** (Go+ObjC) [S: context-labs/mactop README.md; https://github.com/metaspartan/mactop internal/app/ioreport.m:182,541-560,1080-1160,1567-1760; README.md:21,27,727]. Groups `Energy Model`, `GPU Stats`, `CPU Stats`, `AMC Stats` (probed with a 50 ms sample, then PMP fallback), CLPC `Energy Counters`, kperf L1D-miss fallback for bandwidth, DRAM-power-calibrated bandwidth on M5+. Core functions no sudo; fan writes need root. macmon's README still describes mactop as "requires sudo" (outdated, readme.md:490).
- **k06a/macpow** (Rust) [S: https://github.com/k06a/macpow README.md:9,192,204-220; ARCHITECTURE.md:171-177]. Sudoless. macOS ≤26: Energy Model live with no tables; macOS 27+: AppleCLPC accumulators for listed SoCs; unknown SoC/OS: PMP watt histograms + AGX GPU Energy + SMC PSTR. Claims 0.1–1.4% agreement vs entitled traces on M5 Max/27.0.1 [unverified]. Has an M4 (base, Mac16,1) IOReport dump on 27.2.1 in `dumps/` (not M4 Max).
- **binlecode/actop** (Python ctypes) [S: https://github.com/binlecode/actop README.md:11-39,232,270-278,351; docs/TODO-sudo-mode.md]. Sudoless; subscribes Energy Model + CPU Core Performance States + GPU Performance States; bandwidth "N/A if DCS counters not exposed"; per-process GPU time/attributed power needs root (planned `--sudo`).

**Which need sudo on recent macOS** (synthesis): none of the four need sudo for CPU/GPU/ANE/DRAM power on macOS ≤26 [S all four + M]. On macOS 27, sudo is not sufficient for PMGR Energy Model (entitlement) [S macmon, macpow]. Per-process energy of other users' processes and fan/SMC writes need root [S macmon readme.md:88, mactop README.md:173]. AMC byte counters: not available unprivileged on M4 Max [M]; whether root fixes that is **unknown** (not tested; would need sudo).

---

## 3. GAP-PRV-03 — per-kernel GPU counters

- Public Metal [M: `prv/src/probe.swift` → `prv/probe_out.txt`]: one counter set `timestamp` with one counter `GPUTimestamp`; sampling only at stage boundary. No `statistic` or `stageutilization` sets. → per-kernel time only via encoder-boundary sampling or `MTLCommandBuffer.gpuStartTime/gpuEndTime`.
- Private raw counters [M]: `GRCCopyAllCounterSourceGroup` → error "Fail to instantiate AGXGPURawCounterSourceGroup", 0 groups, unentitled. The ioreg entry for the GPU names the plugin: `GPURawCounterBundleName = AGXGPURawCounterBundle`, `GPURawCounterPluginClassName = AGXGPURawCounterSourceGroup` [M ioreg].
- Counter catalogue [M]: AGXMetalPerfCountersExternal.plist: 3905 hashed entries + `DeviceCounters` list (3905). Per-partition counts 0..40 (largest: P1 335, P17 326, P27 227, P30 215, P13/P14 207). Names hashed → we cannot say which are occupancy/stall/cache-hit without Instruments.
- GPU topology from ioreg [M]: `GPUConfigurationVariable` = {num_cores 40, num_gps 16, num_mgpus 4, num_frags 40, core_mask_list (1023×4), gpu_gen 16, gpu_var "C", usc_gen 3}; IOClass AGXAcceleratorG16X; IONameMatched gpu,t6041.
- Private encoder hook [M strings]: `sampledComputeCommandEncoderWithConfig:programInfoBuffer:capacity:` in AGXMetalG16X — shader-profiler path used by Xcode; not callable usefully without the counter plugin.
- Conclusion: per-kernel occupancy / stall / cache counters are **not readable from our own process** without entitlements. Use Xcode Instruments (Metal System Trace / GPU counters) as the external oracle; ix-trace should record encoder-level timestamps + IOReport clocks/power only.

---

## 4. G16 ISA status (feeds GAP-GPU-10)
- dougallj/applegpu README: "reverse engineering the Apple G13 GPU architecture (as used by the M1)"; disassembler/assembler/emulator target G13; latest commits 2025-03..2026-10 add G13 instructions (tex_state_store, sampler_state_store, fmadd32 double-round); no G16 issues found by `gh search issues --repo dougallj/applegpu "M4 OR G16 OR M3 OR G15"` (0 results) [S: https://github.com/dougallj/applegpu].
- Asahi docs: M4 Pro/Max (T604x) "GPU: TBA" [S: https://github.com/AsahiLinux/docs docs/platform/feature-support/m4.md]; codenames M4 Max = H16C / Brava / T6041 [S: docs/hw/soc/soc-codenames.md]; AGX notes (G13 kernel-driver view: UAT = ARM64 page tables, 16K pages, 40-bit GPU VA, firmware-mediated channels) [S: docs/hw/soc/agx.md].
- Local [M]: `metal-arch` → `applegpu_g16s`; `applegpu-nt -archs` includes applegpu_g16g/g16p/g16s, g17*, g18p; metal-tt can compile offline for these targets (applegpu README shows `metal-tt -arch applegpu_g13g`). Disassembly of g16s binaries: no public tool. Untested lead: `AIRNTEmitAssembly` in AGXCompilerCore and the "compiler assembly" dump format string.
- Naming mismatch to remember [M]: IOKit class AGXAcceleratorG16X, Metal bundle AGXMetalG16X, `gpu_var "C"`, Asahi H16C, compiler arch `applegpu_g16s`.

---

## 5. Other measured facts useful to spec
- `recommendedMaxWorkingSetSize` 55,662,788,608 B ≈ 81% of 64 GiB [M] (spec/05 says ≈75% [E] for wired cap; these are different knobs, but the Metal-advertised working set is 81%).
- `maxThreadgroupMemoryLength` 32,768 B [M].
- ANE: 16 cores, h16g, version 208.17 [M ioreg].
- ioreg AGX `IOReportLegend` shows GPU temperature sensors `Tg*a`, power-zone filters, context-switch latency histograms (TA/3D/CL buckets <100us…>=40000us) [M].

---

## 6. Traps
1. Merging `AMC Stats` into a multi-group subscription succeeds but silently drops AMC channels [M]; a monitor would report 0 B/s DRAM. Test: subscribe AMC alone; assert non-NULL or mark bandwidth source = PMP histogram.
2. DCS BW histogram bucket 0 is an underflow bin labelled 32 GB/s on M4 Max; naive Σ(label×count) reports ≥32 GB/s at idle [S mactop ioreport.m:1083-1086; M labels].
3. AGX AF/DCS BW histograms top out at "32GB/s" [M]; using them as GPU DRAM bandwidth caps readings at 32 GB/s during decode.
4. macOS 27 Energy Model freeze + catch-up spikes [S macpow README.md:206]; joules/token from frozen counters = 0 then huge spike. Test: detect counter unchanged across ≥2 samples while GPUPH shows activity.
5. Energy Model units differ by driver: PMGR channels mJ, AGX `GPU Energy` nJ [M]; mixing gives 10^6 error. Always read `IOReportChannelGetUnitLabel`.
6. Channel naming varies by die count: "CPU Energy" vs "DIE_{n}_CPU Energy", "ANE" vs "ANE0" vs "ANE0_{n}" [S macmon metrics.rs:881-888; macpow ARCHITECTURE.md:171].
7. Public Metal counters: dispatch-boundary sampling unsupported [M] — code that calls `sampleCountersInBuffer` per dispatch will fail validation or return garbage.
8. Other agents loading the GPU: our sample showed GPU in P15 and ~8.8 W GPU [M, E from 4419 mJ/0.5 s]; any power/bandwidth measurement on this shared machine needs a quiet-machine check (GPUPH residency + GPU Energy baseline) before and after.

---

## 7. Sources opened
- Local [M]: `dyld_info` on the 8 images above; `ls /System/Library/PrivateFrameworks`, `/System/Library/Extensions`; `ioreg -r -c AGXAccelerator`, `ioreg -r -n ane0`; `plutil` of AGXMetalPerfCountersExternal.plist; probes `prv/src/{iorlist.c,iorsample.c,iorsample2.c,iorsample3.c,probe.swift,grc.swift}`; `xcrun metal --version` (metalfe-32023.883), `metal-arch`, `applegpu-nt -archs`.
- https://github.com/vladkens/macmon — src/sources.rs, src/metrics.rs, src/fallback.rs, src/clpc.rs, readme.md, changelog.md, docs/clpc-discovery.md, docs/powermetrics-sampling.md.
- https://github.com/context-labs/mactop (README: moved) → https://github.com/metaspartan/mactop — internal/app/ioreport.m, ioreport.go, README.md.
- https://github.com/k06a/macpow — README.md, ARCHITECTURE.md, src/ioreport.rs, dumps/README.md, dumps/Mac16,1-M4-macOS-27.2.1/ioreport.txt, tests/ioreport_unavailable.rs.
- https://github.com/binlecode/actop — README.md, actop/ioreport.py, actop/sampler.py, actop/soc_profiles.py, docs/TODO-sudo-mode.md.
- https://github.com/dougallj/applegpu — README.md, commit log, issue search.
- https://github.com/AsahiLinux/docs — docs/hw/soc/agx.md, docs/platform/feature-support/m4.md, docs/hw/soc/soc-codenames.md, docs/hw/soc/accelerators.md.

Extra [M]: `codesign -d --entitlements - /usr/bin/powermetrics` on 26.5.2 shows only `com.apple.private.applegraphicsdevicecontrol` and `com.apple.system-task-ports.inspect` — no `com.apple.private.pmgr.nrg.reporting` yet, consistent with the gate arriving in macOS 27 [S macmon/macpow].

Not done: sudo-only checks (AMC as root, powermetrics comparison), Instruments counter names, any ANE compile/eval call, class-dump of ivars/protocols, entitlement dumps of Apple binaries (codesign -d --entitlements on powermetrics would be read-only and is the next cheap step).
