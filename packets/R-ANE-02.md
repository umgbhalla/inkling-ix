```text
id:         R-ANE-02
level:      L4
module:     ix-apple-private (ANE probes)
status:     partial
owner:      coordinator (NPU probe run)
depends:    —
produces:   probes/npu/ane_*.py + probes/results/ANE-*.txt
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-ANE-02 — findings

Status: **partial**. Full details: `probes/results/ANE.md`; raw data in `probes/results/ANE-*.txt`.

Smallest ANE-preferred Core ML graph tested (transpose 1x128x2304) p50 119.9 us / p99 141.0 us over 2000 runs; identity 201 us; conv 282.9 us; CPU-routed tiny conv floor 30.0 us p50. Includes host/I/O overhead; pure hardware submit->complete needs private _ANEClient. See probes/results/ANE.md, ANE-dispatch.txt.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6,
coremltools 9.0) unless tagged [S]/[E]. Probe sources: `probes/npu/`.
