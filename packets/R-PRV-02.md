```text
id:         R-PRV-02
level:      L4
module:     ix-apple-private
status:     closed
owner:      —
depends:    —
produces:   IOReport channel inventory with units, formats and sudo requirements on M4 Max / macOS 26.5.2
acceptance: Channel list + no-sudo sampling test + privileged-channel report; probe source under probes/prv/
branch:     pk/R-PRV-02
```

## Findings
- `libIOReport.dylib` lives only in the dyld shared cache (`/usr/lib/libIOReport.dylib`), 62 C exports [M].
- `IOReportCopyAllChannels(0,0)` → 10674 channels, 143 groups; formats 9562 simple (1), 962 state (2), 150 histogram (3) [M].
- `IOReportChannelGetUnit` returns an int64 packed unit code, not CFStringRef; use `IOReportChannelGetUnitLabel` (mJ/uJ/nJ/B/MiB/us/24Mticks/events) [M].
- No-sudo subscription/sample works for 142/143 groups; only `AMC Stats` (memory-cache/ANE/GPU/CPU bandwidth counters) returns NULL without privilege [M].
- `Energy Model` (328 channels) samples without sudo: CPU Energy, GPU, GPU SRAM, ANE, DRAM, AMCC, DCS (mJ) and GPU Energy (nJ) all live. 1000 ms ANE matmul load measured ANE 4171 mJ, CPU Energy 2282 mJ, GPU 156 mJ, DRAM 1408 mJ [M].
- `GPU Stats` has power states/temperature/active-idle histograms; `Bandwidth` group is PCIe-only (no DRAM BW); DRAM/ANE bandwidth counters are in privileged `AMC Stats` [M].
- Probes: `probes/prv/ioreport_probe.c`, `probes/prv/ioreport_energy.c`; results in `probes/results/PRV-02.md`, `IOReport.txt`, `IOReport.raw.txt`, `IOReport.energy_*.txt`.
