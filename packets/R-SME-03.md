```text
id:         R-SME-03
level:      L4
module:     ix-hwmodel
status:     open
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/SME.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-SME-03 — findings

Status: **open**. Full details and commands: `probes/results/SME.md`.

Not tested; needs ix-ref cspec ops and bitwise vectors. Notes: B16F32/F16F32/I8I32 native, F16F16/B16B16 absent.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
