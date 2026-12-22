# PRV-02 — IOReport channels on M4 Max / macOS 26.5.2

Machine: Mac16,6 Apple M4 Max, macOS 26.5.2 (25F84), arm64e [M].
Probe: `probes/prv/ioreport_probe.c` (dlopen `/usr/lib/libIOReport.dylib` from dyld shared cache; no sudo),
energy helper `probes/prv/ioreport_energy.c`. Raw output: `probes/results/private/IOReport.raw.txt`
and `IOReport.txt`.

The raw dumps are no longer in the repository: nothing in the engine used them. The programs in `probes/prv` write them again.

## Library location and exports
- `libIOReport` is **only** in the dyld shared cache as `/usr/lib/libIOReport.dylib`; there is no on-disk
  `/usr/lib/libIOReport*` or `/System/Library/PrivateFrameworks/IOReport.framework` [M].
- Dependents: `libSystem`, `CoreFoundation`, `IOKit` [M `dyld_info -dependents`].
- 62 exported C functions [M], including:
  `IOReportCopyAllChannels`, `IOReportCopyChannelsInGroup`, `IOReportCopyChannelsForDriver`,
  `IOReportCopyChannelsOfFormat`, `IOReportCopyFilteredChannels`, `IOReportCreateSubscription`,
  `IOReportCreateSamples`, `IOReportCreateSamplesDelta`, `IOReportCreateSamplesRaw`, `IOReportIterate`,
  `IOReportGetChannelCount`, `IOReportChannelGetGroup/SubGroup/ChannelName/DriverName/Unit/UnitLabel/Format`,
  `IOReportSimpleGetIntegerValue`, `IOReportStateGet*`, `IOReportHistogramGet*`, `IOReportScaleValue`.
- API trap discovered [M]: `IOReportChannelGetUnit` returns an `int64` packed unit code (e.g.
  `0x300007c00000000`), not a CFStringRef; calling `CFStringGetCString` on it crashes. Use
  `IOReportChannelGetUnitLabel` for the human label ("mJ", "uJ", "nJ", "B", "MiB", "us", "24Mticks", "events", …).
  `IOReportChannelGetFormat` returns 1 = simple, 2 = state, 3 = histogram (verified by calling
  `IOReportSimpleGetIntegerValue` only on format 1 and by disassembly).

## Channel enumeration
`IOReportCopyAllChannels(0, 0)` → `IOReportGetChannelCount` = **10674 channels**, **143 groups** [M].
Formats: **9562 simple (fmt=1)**, **962 state (fmt=2)**, **150 histogram (fmt=3)** [M].
Unit label distribution: 6783 no unit, 1550 `events`, 1019 `B`, 590 `24Mticks`, 322 `mJ`, 199 `us`,
114 no-label (code `0xa`), 31 `ns`, 30 `ms`, 10 `MiB`, 6 `Mi`, 6 `mW`, 5 `uJ`, 2 `KiB`, 1 `nJ` [M].

### Groups relevant to performance/power (CopyChannelsInGroup counts)
| Group | Channels | Notes |
|---|---:|---|
| `Energy Model` | 328 | CPU/GPU/ANE/DRAM/etc. energy, mJ/uJ/nJ |
| `GPU Stats` | 242 | GPU power states, temperature, active/idle histograms, context-switch buckets |
| `CPU Stats` | 122 | P/E core performance/voltage states and state-time counters |
| `AMC Stats` | 191 | Memory-cache controller perf counters incl. ANE/GPU/CPU bandwidth (subscription NULL without sudo) |
| `SoC Stats` | 1004 | PMGR counters, events, cluster power states, ANE throttle triggers |
| `Bandwidth` | 10 | PCIe read/write BW only (MiB) |
| `SMC` | 77 | SMC power/state/IO reporting statistics |
| `PMP` | 539 | SOC-NI util BW, DCS/SoC floors (includes ANE lanes) |
| `Core Performance Level` | 3 | ECPU/PCPU/PCPU1 performance levels |
| `GPU UT Engagement` | 16 | GPU UT engagement |
| `GPU UT AggD Stats` | 80 | GPU UT AggD stats |

Full list of all 143 groups and all 10674 channel rows is in `IOReport.raw.txt`; `IOReport.txt` has the
group count table plus notable channel rows with unit codes/labels and formats.

### Key channels found (all no sudo for subscription unless noted)
- `Energy Model | CPU Energy` — unit `0x300007c00000000` (mJ), fmt=1, `AppleT6041PMGR`.
- `Energy Model | GPU` — mJ, fmt=1; `Energy Model | GPU SRAM` — mJ, fmt=1.
- `Energy Model | ANE` — mJ, fmt=1.
- `Energy Model | DRAM` — mJ, fmt=1; `Energy Model | AMCC`, `| DCS` — mJ.
- `Energy Model | GPU Energy` — unit `0x300007600000000` (**nJ**), fmt=1, driver `AGXAcceleratorG16X`.
- `Energy Model` also has per-cluster/per-core `PACC*/EACC*`, `PCPUDTL*`, `ECPUDTL*` (mJ) and PCIe energy (uJ).
- `AMC Stats | Perf Counters`: `ANE AF RD/WR`, `ANE DCS RD/WR`, `ANEXL AF RD/WR`, `ANEXL DCS RD/WR`
  (unit `B`), plus `PCPU*`/`ECPU*` AF/DCS and SLC/GPU counters — **requires privilege** (see below).
- `GPU Stats`: `GPU Performance States | GPUPH` (24Mticks, fmt=2), `GPU Boost Controller Performance States | BSTGPUPH`,
  `GPU Software Performance States | GPU_SW`, `GPU Active Time` / `GPU Idle Time` histograms (fmt=3),
  `GPU Temperature` channels (`Average Sum`, `Tg1a/Tg5a/Tg7a/Tg9a/Tg11a/Tg13a Latest/Min/Max`, unit code `0xa`).
- `CPU Stats`: `CPU Core Performance States` (`PCPU000`..`PCPU150`, `ECPU000`..), `CPU Complex Voltage State Time`
  (`PCPM v1..v20`, `ECPM v1..v7`, unit `us`, fmt=1), `CPU Complex Voltage States` (fmt=2).
- `Bandwidth`: only PCIe port read/write BW (`MiB`) — no DRAM bandwidth channel here.
- `SMC`: `IOP State/status` (24Mticks, fmt=2), `Power` state-time and heap counters.
- ANE-adjacent interrupt channels: `Interrupt Statistics (by index)` has `ane0 0` and `dart-ane0 0`
  first/second-level interrupt counts and time (unitless fmt=1).

## Subscription and sampling without sudo
- `IOReportCreateSubscription(NULL, all_channels, &subscribed, 0, NULL)` → **OK** without sudo [M].
- `IOReportCreateSamples` + `IOReportCreateSamplesDelta` → **OK** [M].
- Per-group subscription loop over all 143 groups: **142 OK, 1 NULL** [M].
  - The only failing group is **`AMC Stats`** (`sub=NULL`, samples=NULL/NULL) → memory-cache/perf
    bandwidth counters need root/privileged access. Treat AMC bandwidth channels as unavailable without sudo.
- Energy Model sampling works without sudo:
  - 500 ms idle sample: CPU Energy 3183 mJ, GPU 82 mJ, ANE not printed (0/none), DRAM 603 mJ,
    AMCC 900 mJ, DCS 1136 mJ, GPU Energy 82,570,346 nJ (`IOReport.energy_idle.txt`) [M].
  - 250 ms single-thread CPU burn: `CPU Energy` delta = 1466 mJ (PACC1_CPU 1430 mJ) [M].
  - 1000 ms ANE matmul load (Core ML `ALL`, 1x2304x1152 fp16 matmul, 1331 predicts/1.601 s):
    **ANE 4171 mJ**, CPU Energy 2282 mJ, GPU 156 mJ, DRAM 1408 mJ, GPU Energy 156,242,588 nJ
    (`IOReport.energy_ane_load.txt`) [M]. This confirms the `Energy Model | ANE` channel is live and
    can measure joules/token without sudo.

## Broken/privileged channels on macOS 26.5.2
- No group failed channel enumeration; all 143 groups returned channels via `CopyChannelsInGroup`.
- `AMC Stats` subscription fails without privilege (`sub=NULL`) [M].
- `IOReportChannelGetUnit` integer return is a trap for naive Swift/C wrappers that expect CFStringRef;
  use `IOReportChannelGetUnitLabel` and treat unit as int64 [M].
- Energy Model `mJ` granularity is coarse (integer mJ); for short single-call measurements use longer
  windows or per-channel deltas.

## Tags
- [M] channel counts, group counts, formats, unit codes, subscription results and energy deltas on this machine.
- [S] `spec/13-research-gaps.md` GAP-PRV-02 context.

## Status
GAP-PRV-02 closed for channel inventory and no-sudo sampling; `AMC Stats` bandwidth counters documented as privileged.
