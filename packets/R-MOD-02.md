```text
id:         R-MOD-02
level:      L0
module:     ix-weights
status:     closed
owner:      research-swarm
depends:    —
produces:   NVFP4 nibble order/low nibble=even k, E4M3 scales, amax/denominator=2688 verified
acceptance: findings+evidence in probes/results/MOD-02.md; numbers tagged [M]/[S]/[E]/[unverified]
branch:     pk/R-MOD-02
```

## Findings

NVFP4 weights U8 packed K/2, scales F8E4M3 [E,N,K/16], amax F32[128], outer_scale_denominator F32[1]=2688.0 verified layers 0/19 both w13/w2 [M]. Low nibble=even k, high nibble=odd k confirmed by SGLang activation pack (cvt PTX operand order) and llama.cpp conversion/inkling2.py:41-44; weight dequant=W e2m1*e4m3*amax/denom; activation fouroversix choose6/4 strict tie keeps6; combined scale (A*amax)*rcp_rn(1536*2688) [S/M].

Evidence, URLs, exact measurements and remaining work: `probes/results/MOD-02.md`.
