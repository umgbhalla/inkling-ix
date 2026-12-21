```text
id:         R-GPU-05
level:      L4
module:     ix-hwmodel
status:     closed
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/GPU.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-GPU-05 — findings

Status: **closed**. Full details and commands: `probes/results/GPU.md`.

Empty dispatch 0.68-0.85 us GPU (1 group), 12.83 us for 2048x256 grid; dispatch+memoryBarrier 0.68 us; single commit->complete p50 72.0 us p90 100.0 p99 123.0; MTLSharedEvent CPU<->GPU roundtrip p50 70.9 us p90 96.9 p99 130.1. Chain in one command buffer; per-layer CPU sync is ~70 us.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
