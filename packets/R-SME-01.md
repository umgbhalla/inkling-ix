```text
id:         R-SME-01
level:      L4
module:     ix-hwmodel
status:     closed
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/SME.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-SME-01 — findings

Status: **closed**. Full details and commands: `probes/results/SME.md`.

SME2 4-tile throughput [M] per dtype x threads: 1 thread f32 1.95 / f16 3.96 / bf16 3.98 TFLOPS / int8 15.90 TOPS; saturates ~4.05 / 8.21 / 8.10 TFLOPS / 33.54 TOPS at 12 threads. 2x saturation implies 2 SME units (one per 6-core P cluster). SVL=64 B.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
