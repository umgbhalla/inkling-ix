```text
id:         R-MOD-05
level:      L0
module:     ix-spec
status:     closed
owner:      research-swarm
depends:    —
produces:   Short-conv dtype/state/index conventions resolved with SGLang citations
acceptance: findings+evidence in probes/results/MOD-01.md; numbers tagged [M]/[S]/[E]/[unverified]
branch:     pk/R-MOD-05
```

## Findings

Static conv weights [D,4] last tap=current; order fma tap0(lag3)..tap3(lag0)+residual*5^-1/2; dynamic static_w[lag,c]+bf(proj(ξ)) lag0=current, mul then fma lags1-3,+residual*1/3; state shape [slot,3,channels] oldest->newest, after t holds (x_{t-2},x_{t-1},x_t); slot0 padding excluded; bf16 weights/output, state bf16 assumed by pool/tests [S].

Evidence, URLs, exact measurements and remaining work: `probes/results/MOD-01.md`.
