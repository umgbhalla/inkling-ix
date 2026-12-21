# 05. Hardware model and joint search

## Machine (measured on this Mac [M] unless tagged)

| Part | Value |
|---|---|
| Model | Mac16,6, Apple M4 Max, macOS 26.5.2 (25F84), Xcode 26.6, Metal 4 |
| CPU | 12 P + 4 E cores; P L1d 128 KB; P L2 16 MB per 6 cores; E L2 4 MB; 128 B lines; 16 KB pages |
| CPU matrix | SME + SME2 (SVL 64 B), BF16, I8MM; sysctl `SME_F32F32=1`, `SME_B16F32=1`, `SME_F16F32=1`, `SME_I8I32=1`, `FEAT_SME_F64F64=1`, `FEAT_SME_I16I64=1`, `FEAT_SME_F16F16=0`, `FEAT_SME_B16B16=0` [M] |
| SME2 numerics | FMOPA fp32 = fused fma chain; FMOPA fp16→fp32 = pair sum RNE then RNE add; BFMOPA bf16→fp32 = round-to-odd pair sum and round-to-odd add; all bit-exactly reproducible by scalar models (256/256) [M probes/results/CLEAN.md] |
| SME2 measured | 1 thread f32 1.95 / f16 3.96 / bf16 3.98 TFLOPS / int8 15.90 TOPS; 12 threads ~4.05 / 8.21 / 8.10 TFLOPS / 33.54 TOPS; 2 units (one per P cluster); switch cost ~11.5 ns (sm) / 7.4 ns (za) [M] |
| GPU | 40 cores, Metal 4; device limits: 1024 threads/threadgroup, 32 KiB threadgroup memory, 32 execution width, 38.88 GiB max buffer [M] |
| GPU compute | simdgroup_matrix peak ~14.98 TFLOPS fp16 and fp32; bf16 EXISTS in MSL ≥ 3.1 (`bfloat` scalar with RNE conversion, `simdgroup_bfloat8x8`) [M probes/results/CLEAN.md]; bf16 MMA throughput not yet measured; MPP matmul2d peak 13.93 TFLOPS (1024³) [M] |
| Memory | 64 GB unified; 546 GB/s Apple spec [S]; measured sustained read 475–523 GB/s, copy 436–440 GB/s, write 393–410 GB/s (≤4 GB) [M]; SLC knee ~32–48 MB (unclean); clean re-run: read ≥ 840 GB/s through 40 MB, 794 at 48 MB, 698 at 64 MB, 510 GB/s at 1 GB → cache effect ~40–64 MB [M probes/results/CLEAN.md] (read 827 GB/s at 32 MB → 601 GB/s at 48 MB) [M] |
| GPU wired cap | iogpu.wired_limit_mb = 0 → recommendedMaxWorkingSetSize = 55,662,788,608 B (51.84 GiB = 81% of 64 GiB); maxBufferLength 41,747,087,360 B; hard simultaneous cap not isolated (56 GiB touched sequentially without error) [M/partial] |
| GPU latency | empty dispatch 0.68–0.85 µs GPU (1 group), 12.83 µs (2048×256 grid); dispatch+barrier 0.68 µs; commit→complete p50 72 µs / p99 123 µs (unclean run); clean harness re-run p50 98.0 ± 1.4 µs, empty dispatch 1.19 µs, dispatch+barrier 0.79 µs [M probes/results/CLEAN.md]; shared-event roundtrip p50 71 µs (unclean; clean re-run mean p50 95 µs) [M] |
| GPU watchdog | no kill observed for single compute command buffer up to 63.6 s display asleep / 18 s display on [M lower bound] |
| GPU floats | fp32 denormals FLUSHED to zero in safe, relaxed and fast modes (inputs and results) [M probes/results/CLEAN.md; earlier "preserved" result was wrong]; mul+add contracts to FMA 1024/1024 for safe/relaxed/fast mathMode; exp/log/sin/rsqrt ≤6/3/2/1 ULP, tanh ≤403 ULP and tanh(≤1e-10)=0 [M] |
| Neural Engine | 1 unit, 16 cores, architecture h16g; light Core ML fp16 matmul K=2304,N=1152 ~5.3 TFLOPS (M=1 CPU-routed 0.038–0.136 ms); compute plan prefers ANE for M≥128, CPU for M≤64 [M/partial] |
| SSD | Apple AP1024Z 1 TB [M from spec]; 322 GiB free at probe start (300 GiB after 16 GiB scratch) [M] |
| Co-execution | GPU read vs 12 CPU threads +0.67% time; GPU MMA 15.56 vs 15.52 TFLOPS with 12-thread SME load; 30 s AC sustained GPU MMA 15.56 TFLOPS stable [M/partial] |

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
t_verify(k) includes union-of-experts bytes: E[|∪ experts over k+1 tokens|] × 4.48 MB per (NVFP4 visit, expert) [35.8 MB/visit for 8 experts] or × 8.21 MB per (MXFP8 visit, expert) [65.7 MB/visit for 8 experts]; per-slot vs dedup kernel bandwidth caveat (GAP-SRC-02, SRC-02 2610.34440)
~~~

bytes(op), flops(op), barriers(op) are exact counts from ix-spec. Calibrate until predictions are within ±10% of measured.

## Three separate checks (from SOLAR)
1. **Numeric agreement**: kernel output vs ix-ref C, bitwise.
2. **Counting**: bytes, FLOPs, barriers per op from ix-spec, checked against hardware counters or timing ratios.
3. **Hardware model**: predicted time vs measured time, ±10%.
A plan is trusted only when all three pass; a fast result that fails check 1 is a bug, not a speedup.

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
