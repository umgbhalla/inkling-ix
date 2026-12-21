```text
id:         R-ANE-06
level:      L4
module:     ix-apple-private (ANE probes)
status:     closed
owner:      coordinator (NPU probe run)
depends:    —
produces:   probes/npu/ane_*.py + probes/results/ANE-*.txt
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-ANE-06 — findings

Status: **closed**. Full details: `probes/results/ANE.md`; raw data in `probes/results/ANE-*.txt`.

ANE fp16 matmul accumulates in fp16 (not fp32) [M]: crafted 2048 + 2303*1 exact 4351 gives 3200 at K=2304; K sweep matches fp16 accumulation split into two K/2 halves (exact block order caveat). Random 128x2304x128: ALL == CPU_ONLY bit-identical 16384/16384, only 772/16384 exact vs fp16(fp32ref), max abs err 39.8. Final rounding RNE (1.0009765625*1.5 -> 0x3e02). Consequence: ANE fp16 is L4-only vs fp32 cspec. See probes/results/ANE.md, ANE-numerics.txt, ANE-numerics2.txt.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6,
coremltools 9.0) unless tagged [S]/[E]. Probe sources: `probes/npu/`.
