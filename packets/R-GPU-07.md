```text
id:         R-GPU-07
level:      L4
module:     ix-hwmodel
status:     closed
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/GPU.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-GPU-07 — findings

Status: **closed**. Full details and commands: `probes/results/GPU.md`.

fp32 denormals preserved (no FTZ); mul+add contracted to FMA 1024/1024 for safe/relaxed/fast mathMode (no effect measured); ULP: exp max6, log max3, sin max2, rsqrt max1, tanh max403 and tanh(<=1e-10)=0. simd_sum deterministic across lanes; exact order unproven.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
