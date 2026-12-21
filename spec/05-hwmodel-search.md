# 05. Hardware model and joint search

## Machine (measured on this Mac [M] unless tagged)

| Part | Value |
|---|---|
| Model | Mac16,6, Apple M4 Max, macOS 26.5.2 (25F84) |
| CPU | 12 P + 4 E cores; P L1d 128 KB; P L2 16 MB per 6 cores; E L2 4 MB; 128 B lines |
| CPU matrix | SME + SME2 (SVL 64 B), BF16, I8MM; SME F32/B16F32/F16F32/I8I32 outer products [M sysctl] |
| GPU | 40 cores, Metal 4 |
| Memory | 64 GB unified; ~546 GB/s [S Apple]; 16 KB pages |
| GPU wired cap | iogpu.wired_limit_mb = 0 → default ≈ 75% [E] |
| Neural Engine | present; private frameworks AppleNeuralEngine, ANECompiler, Espresso [M] |
| SSD | Apple AP1024Z 1 TB |

## Probes (ix-hwmodel)

| Probe | Method | Feeds |
|---|---|---|
| P-BW | read / write / copy kernels, sizes 64 KB → 16 GB | bandwidth curve, SLC knee |
| P-MMA | simdgroup matrix fp16/bf16 peak | prefill compute term |
| P-DEQ | FP4/FP8 unpack throughput | dequant term |
| P-BAR | barrier / dispatch / commit→complete latency | per-visit overhead |
| P-SYNC | CPU↔GPU shared-memory signal round trip | CPU run-ahead depth |
| P-SSD | sequential + random 16 KB, cached vs F_NOCACHE | KV/prefix tier policy |
| P-MMAP | page-fault cost on cold weights | cold start |
| P-THERM | 10-min sustained loop | sustained clock factor |
| P-WD | longest command buffer before watchdog | command buffer cap |
| P-SME | SME2 outer-product peak on P cores | CPU co-execution option |
| P-ANE | private ANE matmul throughput (spec/08) | ANE co-execution option |

Output: `machine.json` keyed to (hw.model, macOS build, Metal compiler version).

## Cost model

~~~text
t(op)     = max(bytes(op)/BW(size), flops(op)/peak(dtype)) + barriers(op)·t_bar + t_launch
t(token)  = Σ_{48 visits} Σ_ops t(op) + KV_bytes(L_ctx)/BW + t_sample
t(prefill chunk C) = Σ ops at M = C (compute-bound regime)
t(spec, k, α) = [t_draft(k) + t_verify(k)] / E[accepted+1],  E = (1 − α^(k+1)) / (1 − α)
t_verify(k) includes union-of-experts bytes: E[|∪ experts over k+1 tokens|] × 4.48 MB per layer visit
~~~

bytes(op), flops(op), barriers(op) are exact counts from ix-spec. Calibrate until predictions are within ±10% of measured.

## Joint search space

| Axis | Knobs | Rule |
|---|---|---|
| Engine, exact (L0/L1) | fusion boundaries, tile sizes, threadgroup sizes, chunk size, expert order, prefetch, graph recording, run-ahead depth, plan switch points, CPU/GPU/ANE placement of exact-equal ops | search freely |
| Sampling (L2) | spec on/off, drafter, k, tree shape | search freely |
| Model, lossy (L4) | KV dtype, dense weight dtype, pass sharing, pass count, expert pruning | Pareto front speed vs (KL, top-1, PPL, evals) under a user budget |
| Workload | L_in, L_out, batch, prefix-hit rate | the grid every plan is scored on |

Procedure:

~~~text
enumerate ─▶ cost model prunes ─▶ top-N real paired runs ─▶ plan table per (L_in, L_out, B) region
                                                    └──▶ FAST Pareto front with measured accuracy
~~~

Workload grid: L_in ∈ {16, 256, 1K, 4K, 16K, 64K, 128K, 512K} × L_out ∈ {1, 16, 256, 2K, 16K} × B ∈ {1, 2, 4, 8}.
