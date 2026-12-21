```text
id:         R-MOD-07
level:      L1
module:     ix-weights
status:     partial
owner:      research-swarm
depends:    —
produces:   llama.cpp 1.2.0 and MLX PR #2086 support architecture; Base untested/unconverted
acceptance: findings+evidence in probes/results/MOD-07-08.md; numbers tagged [M]/[S]/[E]/[unverified]
branch:     pk/R-MOD-07
```

## Findings

Local llama.cpp 1.2.0 build 13368 commit 7b923e60a contains llama_model_inkling2 and _loop; source supports fixed 3 passes/per-visit cache, no MTP needed; conversion supports Base architecture but only instruct GGUF published (ggml-org/unsloth); no Base GGUF found. MLX PR #2086 still open unmerged (head jundot@7768808, updated 2026-12-18), validates only Inkling-2-Mini instruct; Base untested; no weights downloaded [M/S].

Evidence, URLs, exact measurements and remaining work: `probes/results/MOD-07-08.md`.
