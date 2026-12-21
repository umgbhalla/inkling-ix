```text
id:         R-CO-01
level:      L4
module:     ix-hwmodel
status:     partial
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/CO.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-CO-01 — findings

Status: **partial**. Full details and commands: `probes/results/CO.md`.

GPU 1GiB read alone 482.0 GB/s; with 12 CPU FMA-spin threads 478.8 GB/s (+0.67% time); with 12 CPU memory-load threads 503.9 GB/s (no slowdown). Clean GPU half MMA 15.56 vs 15.52 TFLOPS with 12-thread SME f16 load; SME 8.36 vs 8.37 TFLOPS -> no measurable mutual slowdown. ANE pairs and saturating-load 3x3 matrix still open.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
