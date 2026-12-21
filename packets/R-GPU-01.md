```text
id:         R-GPU-01
level:      L4
module:     ix-hwmodel
status:     closed
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/GPU.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-GPU-01 — findings

Status: **closed**. Full details and commands: `probes/results/GPU.md`.

DRAM bandwidth curve 64KB..16GB [M]: sustained read 475-503 GB/s, copy 436-440 GB/s, write 393-409 GB/s up to 4GB; small sizes dispatch-limited; 16MB peak 725/729/895 GB/s; >4GB writes drop under memory pressure.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
