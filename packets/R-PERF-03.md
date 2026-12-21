```text
id:         R-PERF-03
level:      L0
module:     ix-weights
status:     closed
owner:      research-swarm
depends:    —
produces:   Byte budget recomputed from actual safetensors header of Inkling-2-Mini-Base
acceptance: findings+evidence in probes/results/PERF-03.md; numbers tagged [M]/[S]/[E]/[unverified]
branch:     pk/R-PERF-03
```

## Findings

Exact 48-visit dense 2,730,577,920 B (2.7306 GB) vs spec 2.72; experts top8 1,839,368,982 B (1.8394 GB, spec 1.84 correct); unembed full 926,318,592 B (0.9263 GB; real-vocab 921,867,264 B); core total 5.4963 GB [M]. Header fetched via HTTP Range (148,408 B header; file 19,526,019,168 B).

Evidence, URLs, exact measurements and remaining work: `probes/results/PERF-03.md`.
