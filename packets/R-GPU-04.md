```text
id:         R-GPU-04
level:      L4
module:     ix-hwmodel
status:     closed
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/GPU.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-GPU-04 — findings

Status: **closed**. Full details and commands: `probes/results/GPU.md`.

MTL4 tensor/argument-table/residency-set API works; MPP matmul2d compiles and runs on M4 via MTL4. MPP half->f32 peak 13.93 TFLOPS (1024^3), 12.70 at 4096^3, comparable to hand simdgroup 15.0. No extra M4 acceleration; decision: hand kernels for exactness, MPP optional.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
