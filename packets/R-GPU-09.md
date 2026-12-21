```text
id:         R-GPU-09
level:      L4
module:     ix-hwmodel
status:     closed
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/GPU.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-GPU-09 — findings

Status: **closed**. Full details and commands: `probes/results/GPU.md`.

Device limits [M]: maxTotalThreadsPerThreadgroup 1024, execution width 32, threadgroup memory 32 KiB, maxBufferLength 38.88 GiB, recommendedMaxWorkingSetSize 51.84 GiB, argument buffers tier 2, RW texture support 2, only timestamp counter set; all families apple7..9/mac2/metal3/metal4 true.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
