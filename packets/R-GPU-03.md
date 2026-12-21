```text
id:         R-GPU-03
level:      L4
module:     ix-hwmodel
status:     closed
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/GPU.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-GPU-03 — findings

Status: **closed**. Full details and commands: `probes/results/GPU.md`.

No bf16 type in MSL on M4 (bfloat16 incomplete, __HAVE_BFLOAT__ undefined). simdgroup_matrix peak: half 14.98 TFLOPS, float 14.98 TFLOPS (float 8x8x8 GEMM err 6.2e-6 vs fp64). bf16 must be emulated.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
