```text
id:         R-MOD-09
level:      L1
module:     ix-spec
status:     closed
owner:      research-swarm
depends:    —
produces:   Profile-S SGLang W4A4 path/backends documented; MMA inner order unknown
acceptance: findings+evidence in probes/results/MOD-09.md; numbers tagged [M]/[S]/[E]/[unverified]
branch:     pk/R-MOD-09
```

## Findings

Profile-S pinned B200/SM100 primary: FA4 attention, --bf16-gemm-backend torch, TP4/EP4 cookbook; NVFP4 routed_quant.cuh + CuTe tcgen05 block-scaled grouped GEMM, MXFP8 Triton tl.dot_scaled fast_math=True -> bf16; SM120 uses FlashInfer/CUTLASS BF16 raw accumulators + consumer outer scales; SM90 uses Marlin fake-quant BF16; dense K-groups only K>=2560, controller 5-group K=4608 [S]. Inner MMA reduction order not exposed.

Evidence, URLs, exact measurements and remaining work: `probes/results/MOD-09.md`.
