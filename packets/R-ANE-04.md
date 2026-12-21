```text
id:         R-ANE-04
level:      L4
module:     ix-apple-private (ANE probes)
status:     partial
owner:      coordinator (NPU probe run)
depends:    —
produces:   probes/npu/ane_*.py + probes/results/ANE-*.txt
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-ANE-04 — findings

Status: **partial**. Full details: `probes/results/ANE.md`; raw data in `probes/results/ANE-*.txt`.

No failure up to weight 302 MB (M=128,K=2304,N=65536; cold load 8.63 s, p50 2.66 ms), K=65536, N=65536; 32 resident MLModel instances of 5.3 MB model loaded in 0.35 s warm, all predicted, RSS 79.2 MB. Max dims / on-chip SRAM / exact resident ceiling not reached; SRAM not queryable publicly. See probes/results/ANE.md, ANE-limits.txt, ANE-resident.txt.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6,
coremltools 9.0) unless tagged [S]/[E]. Probe sources: `probes/npu/`.
