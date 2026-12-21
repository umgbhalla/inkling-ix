```text
id:         R-GPU-12
level:      L4
module:     ix-hwmodel
status:     partial
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/GPU.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-GPU-12 — findings

Status: **partial**. Full details and commands: `probes/results/GPU.md`.

Defaults wired_limit_mb=0; recommendedMaxWorkingSetSize=55,662,788,608 B (51.84 GiB = 81% of 64 GiB); maxBufferLength=41,747,087,360 B. Lazy allocation 60 GiB succeeded; GPU-touched sequential 56 GiB succeeded under severe memory pressure with no error. Hard simultaneous wired cap not isolated.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
