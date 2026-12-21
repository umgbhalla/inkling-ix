```text
id:         R-GPU-02
level:      L4
module:     ix-hwmodel
status:     closed
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/GPU.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-GPU-02 — findings

Status: **partial**. Full details and commands: `probes/results/GPU.md`.

SLC knee measured with occupancy-correct grid [M]: read peaks 827 GB/s at 32 MB, 751 at 40 MB, drops to 601 GB/s at 48 MB and 572 at 64 MB; copy peaks 904 GB/s at 20 MB, 699 at 24 MB, 525 at 32 MB -> SLC capacity estimate ~32-48 MB.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
