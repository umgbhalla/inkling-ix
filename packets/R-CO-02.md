```text
id:         R-CO-02
level:      L4
module:     ix-hwmodel
status:     partial
owner:      coordinator (hardware probe run)
depends:    —
produces:   probes/results/CO.md + probe sources under probes/
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-CO-02 — findings

Status: **partial**. Full details and commands: `probes/results/CO.md`.

CPU<->GPU MTLSharedEvent roundtrip p50 70.9 us p90 96.9 p99 130.1 us; commit->complete p50 72.0 us; in-encoder dispatch+barrier 0.68 us. Shared-memory spin flag probe failed to observe CPU write (ack=0). ANE<->GPU sync not measured.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6) unless
tagged [S]/[E]. Probe sources are in `probes/`.
