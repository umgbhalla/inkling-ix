```text
id:         R-ANE-08
level:      L4
module:     ix-apple-private
status:     partial
owner:      —
depends:    —
produces:   Initial Core ML model load/compile timings and cache observation
acceptance: Compile times for 1/6/24-layer graphs [M] and cross-run cache yes/no
branch:     pk/R-ANE-08
```

## Findings
- Model load/compile via coremltools `MLModel(path)`: 32–48 ms (64³ tiny), 55–152 ms (1×2304×1152), 70–585 ms (1×2304×3072); ANE path ~0.57 s vs 70 ms CPU-only for the large graph [M].
- Repeated load of same 1×2304×3072 `.mlpackage` in one process: 1691 ms then 1573 ms; `~/Library/Caches/com.apple.e5rt.e5bundlecache` exists, but no dramatic repeat-load speedup observed [M].
- 1/6/24-layer graph scaling and compiled `.mlmodelc` reuse/cache hit behaviour remain open.
- Details: `probes/results/ANE.md`, `probes/results/private/ANE.raw.txt`.
