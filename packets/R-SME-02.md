```text
id:         R-SME-02
level:      L4
module:     ix-hwmodel
status:     closed
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/SME.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-SME-02 — findings

Status: **closed**. Full details and commands: `probes/results/SME.md`.

2 SME units inferred from 2x scaling saturation across up to 12 threads. Mode switch cost: smstart/smstop sm 11.51 ns, za 7.40 ns, sm+za+zero 16.33 ns. Single ZA tile is latency-bound; use >=4 tiles.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
