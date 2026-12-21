```text
id:         R-CO-02
level:      L4
module:     ix-hwmodel / ix-apple-private
status:     partial
owner:      coordinator (co-execution/TDP web+local research)
depends:    —
produces:   probes/results/CO-TDP.md + TDP-*.txt
acceptance: findings tagged [M]/[S]/[E]; status updated in spec/13
branch:     —
```

# GAP-CO-02 — findings

Status: **partial**. Details: `probes/results/CO-TDP.md`.

Local: CPU↔GPU MTLSharedEvent roundtrip p50 70.9 µs / p99 130.1 µs (500 samples); commit→complete p50 72.0 µs; in-encoder dispatch+barrier 0.68 µs; smallest ANE-preferred Core ML graph p50 119.9 µs / p99 141 µs (2000 runs); CPU tiny floor ~30 µs. Web: Inkling port ANE 214 µs sync + 13.4% GPU BW; Anemll M6 ANE start-up 0.20–0.27 ms/call. ANE↔GPU hardware event path still untested.
Per-layer ANE/GPU fragmentation is dominated by dispatch/sync overhead; prefer fused large graphs/coarse chunks.
