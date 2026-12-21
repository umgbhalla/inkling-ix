```text
id:         R-ANE-01
level:      L4
module:     ix-apple-private (ANE probes)
status:     partial
owner:      coordinator (NPU probe run)
depends:    —
produces:   probes/npu/ane_*.py + probes/results/ANE-*.txt
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-ANE-01 — findings

Status: **partial**. Full details: `probes/results/ANE.md`; raw data in `probes/results/ANE-*.txt`.

fp16 matmul sweep 32 shapes done [M]: peak 9.88 TFLOPS at M=2304,K=2304,N=3072 (p50 3.301 ms); 9.61 TFLOPS at 2304x1152x2304; routing M<=64 CPU for 2304x1152, ANE preferred M>=128 or for 64x2304x3072; M=2304,K=2304,N=128 ANE slower than CPU_ONLY (996 vs 555 us). int8 matmul unavailable via public MIL (matmul accepts fp16/fp32/int32 only). Full tables: probes/results/ANE.md, ANE-sweep.txt.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6,
coremltools 9.0) unless tagged [S]/[E]. Probe sources: `probes/npu/`.
