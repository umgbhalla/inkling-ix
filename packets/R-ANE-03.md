```text
id:         R-ANE-03
level:      L4
module:     ix-apple-private (ANE probes)
status:     partial
owner:      coordinator (NPU probe run)
depends:    —
produces:   probes/npu/ane_*.py + probes/results/ANE-*.txt
acceptance: findings recorded with [M]/[S]/[E] tags; status updated in spec/13
branch:     —
```

# GAP-ANE-03 — findings

Status: **partial**. Full details: `probes/results/ANE.md`; raw data in `probes/results/ANE-*.txt`.

fp16 op support matrix [M]: ANE-supported for matmul/linear/conv/transpose/softmax/layer_norm/tanh/sigmoid/silu/gelu/exp/log/sqrt/rsqrt/pow/relu/add/mul/div/maximum/select/reduces/concat/reshape/slice/tile/cast/avg_pool/instance_norm/l2_norm; NOT ANE-supported: topk, reduce_argmax, cumsum (CPU/GPU only). Preferred ANE standalone: matmul/linear/conv/transpose; standalone pointwise preferred CPU. fp32/int8/bf16 and gather/pad/SDPA untested. See probes/results/ANE.md, ANE-ops.txt.

All measured numbers are [M] on Mac16,6 (Apple M4 Max, 64 GB, macOS 26.5.2 25F84, Xcode 26.6,
coremltools 9.0) unless tagged [S]/[E]. Probe sources: `probes/npu/`.
