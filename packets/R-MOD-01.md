```text
id:         R-MOD-01
level:      L0
module:     ix-spec
status:     partial
owner:      research-swarm
depends:    —
produces:   refmath v1 line-by-line audit errata, 7 findings, citations to SGLang source
acceptance: findings+evidence in probes/results/MOD-01.md; numbers tagged [M]/[S]/[E]/[unverified]
branch:     pk/R-MOD-01
```

## Findings

Errata found: (1) L23 router K-groups false (K=2304<2560 -> plain f32 mm; already PLAN_FINAL errata); (2) L4 controller K=4608 has 5 groups (4x1024+512), split only tokens<=4096; (3) Q2 exact quant uses fdiv/fmul/rcp and specific pairwise+shuffle error tree, not refmath simplified divisions; (4) Q3 scale association (A*amax)*rcp_rn(1536*denom) and SM120 raw bf16 GEMM before scale; (5) X1 scale not replicated across 32 rows; (6) X2 raw=amax*(1/448), inverse=rcp_rn(scale); prefill rsqrt exactness unverified [S/M].

Evidence, URLs, exact measurements and remaining work: `probes/results/MOD-01.md`.
