```text
id:         R-GPU-08
level:      L4
module:     ix-hwmodel
status:     partial
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/GPU.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-GPU-08 — findings

Status: **partial**. Full details and commands: `probes/results/GPU.md`.

float simdgroup_matrix 8x8x8: row-0 bits invariant across 20 random changes to rows 1-7; repeated runs bit-identical. Half path row-independence still to test.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
