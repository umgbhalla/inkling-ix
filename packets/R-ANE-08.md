```text
id:         R-ANE-08
level:      L4
module:     ix-apple-private (ANE probes)
status:     closed
owner:      coordinator (NPU probe run)
depends:    —
produces:   probes/npu/ane_*.py + probes/results/ANE-*.txt
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-ANE-08 — findings

Status: **closed**. Full details: `probes/results/ANE.md`; raw data in `probes/results/ANE-*.txt`.

Compile/load/cache measured [M] (chain L=1/6/24): convert 34/84/298 ms; coremlcompiler 55/55/59 ms; .mlmodelc 5.31/7.97/7.98 MB; cold load 186/311/574 ms; warm load same model in fresh process ~30 ms (6-19x speedup). Cache path ~/Library/Caches/<exe>/com.apple.e5rt.e5bundlecache (ane_run grew 406 MB). Cold load scales with weight size ~28 ms/MB up to 302 MB 8.63 s. See probes/results/ANE.md, ANE-compile.txt.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6,
coremltools 9.0) unless tagged [S]/[E]. Probe sources: `probes/npu/`.
