```text
id:         R-MOD-03
level:      L0
module:     ix-weights
status:     closed
owner:      research-swarm
depends:    —
produces:   MXFP8 dtype/layout verified: F8E4M3 weights, per-row UE8M0 [E,N,K/32] scales
acceptance: findings+evidence in probes/results/MOD-03.md; numbers tagged [M]/[S]/[E]/[unverified]
branch:     pk/R-MOD-03
```

## Findings

MXFP8 layers 20-23: weights F8_E4M3 [E,N,K], scales U8 [E,N,K/32] UE8M0 per row per 32-col block; actual bytes show all 2304 rows unique per expert, NOT replicated across 32 rows despite hf_quant_config weight_block_shape [32,32]; llama.cpp conversion warns same and uses (1,32) [M/S]; no amax/denominator; dequant e4m3*2^(byte-127); activation X2 verified (raw=amax*1/448, clamp, rcp_rn scale, e=0/255 special).

Evidence, URLs, exact measurements and remaining work: `probes/results/MOD-03.md`.
