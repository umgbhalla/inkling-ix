```text
id:         R-MOD-06
level:      L0
module:     ix-spec
status:     closed
owner:      research-swarm
depends:    —
produces:   Attention-residual block/boundary/output_query/cross-pass details resolved with citations
acceptance: findings+evidence in probes/results/MOD-01.md; numbers tagged [M]/[S]/[E]/[unverified]
branch:     pk/R-MOD-06
```

## Findings

AR A1-A6 verified (f32 addend unrounded, rsqrt(mean+1e-6), normalized values, scaled queries H^-1/2, f32 output); block boundary every 6 layers; MLP boundary AR(B++[P,A]), non-boundary AR(B+[P+A]); cross-pass bank=(B2,B3) previous pass, queries order attn/k/v/mlp*H^-1/2; output query+norm verified; caveat prefill cute.math.rsqrt exactness unverified [S].

Evidence, URLs, exact measurements and remaining work: `probes/results/MOD-01.md`.
