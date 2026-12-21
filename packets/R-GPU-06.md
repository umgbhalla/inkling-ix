```text
id:         R-GPU-06
level:      L4
module:     ix-hwmodel
status:     closed
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/GPU.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-GPU-06 — findings

Status: **closed**. Full details and commands: `probes/results/GPU.md`.

No watchdog kill observed: busy compute kernel completed at 63.6 s with display asleep (targets up to 120 s, err=nil) and 18.0 s with display awake. Lower bound only; exact maximum not reached.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
