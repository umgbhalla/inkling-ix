```text
id:         R-ANE-07
level:      L4
module:     ix-apple-private (ANE probes)
status:     closed
owner:      coordinator (NPU probe run)
depends:    —
produces:   probes/npu/ane_*.py + probes/results/ANE-*.txt
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-ANE-07 — findings

Status: **closed**. Full details: `probes/results/ANE.md`; raw data in `probes/results/ANE-*.txt`.

Capability comparison table built from symbol inventory [S] and read-only _ANEDeviceInfo [M]: private path adds _ANECCompile*, in-memory MIL models, IOSurface/Metal-buffer aliasing, shared events/chaining, mutable weights, QoS/perf stats, custom compiler options; e5rt 292 symbols. No private compile/evaluate/weight-update experiment run. See probes/results/ANE.md and PRV-01.md.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6,
coremltools 9.0) unless tagged [S]/[E]. Probe sources: `probes/npu/`.
