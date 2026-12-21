```text
id:         R-CO-03
level:      L4
module:     ix-hwmodel
status:     open
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/CO.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-CO-03 — findings

Status: **open**. Full details and commands: `probes/results/CO.md`.

IOReport Energy Model works without sudo (see PRV-02: ANE 4171 mJ, CPU 2282 mJ, GPU 156 mJ, DRAM 1408 mJ under ~1.6s ANE load). Clean 30 s AC sustained GPU MMA: 15.56 TFLOPS stable throughout (no throttling) [M]. All-units co-load + IOReport clock/energy curves still needed.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
