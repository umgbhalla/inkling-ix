```text
id:         R-PERF-01
level:      L1
module:     ix-research
status:     partial
owner:      research-swarm
depends:    —
produces:   Availability/blockers/commands for llama.cpp/MLX/transformers; no weights downloaded/benchmarked
acceptance: findings+evidence in probes/results/PERF-01.md; numbers tagged [M]/[S]/[E]/[unverified]
branch:     pk/R-PERF-01
```

## Findings

Feasibility checked without weight download: llama.cpp 1.2.0 supports Inkling2/loop architecture and NVFP4 GGUF exists for instruct (~17.6 GB); Base needs conversion/quantization; MLX #2086 open/unmerged and only instruct; transformers 5.27.1 CPU reference available. No tok/s/TTFT measured; commands/blockers documented [M/S].

Evidence, URLs, exact measurements and remaining work: `probes/results/PERF-01.md`.
