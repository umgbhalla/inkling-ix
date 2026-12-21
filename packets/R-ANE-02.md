```text
id:         R-ANE-02
level:      L4
module:     ix-apple-private
status:     partial
owner:      —
depends:    —
produces:   Initial ANE dispatch/tiny-graph latency observations
acceptance: Submit→complete latency distribution (p50/p99) for tiny/empty graph, both public and private paths
branch:     pk/R-ANE-02
```

## Findings
- Core ML predict latency on a tiny 64×64×64 matmul: 0.044–0.052 ms p50 across compute units (includes Python/CoreML overhead; not isolated ANE latency) [M].
- ANE-routed M=128×2304→1152 matmul: 0.202 ms p50 ALL vs 0.209 ms CPU_ONLY; M=64: 0.141 ms ALL vs 0.137 ms CPU_ONLY [M].
- Decode-shaped M=1 matmuls are CPU-preferred: 0.038 ms (2304→1152) and 0.136 ms (2304→3072) p50 [M].
- True ANE submit→complete latency (empty/tiny ANE graph, p50/p99, private `_ANEClient` path) still open.
- Details: `probes/results/ANE.md`, `probes/results/private/ANE.raw.txt`.
