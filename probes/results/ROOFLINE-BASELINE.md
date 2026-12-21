# Roofline / design bounds: prefill and decode separately on this M4 Max

Machine: Mac16,6 Apple M4 Max 64 GB, measured [M] unless tagged.
Inputs: spec/01-model.md byte model (5.4963 GB/token core: dense 2.7306 + experts 1.8394 + unembed 0.9263 GB);
GPU simdgroup peak 14.98–15.0 TFLOPS fp16/fp32, MPP 13.9 TFLOPS [M]; sustained DRAM read 475–523 GB/s,
copy 436–440 GB/s [M]; CPU SME f16 8.21 TFLOPS / f32 4.05 TFLOPS / int8 33.5 TOPS [M]; ANE fp16 9.5–14.5
TFLOPS sustained [M, L4-only numerics]; active params 5.4B with 3 passes → ~10.8 GFLOP/token [S spec/01].

## Decode (bandwidth-bound)

Per-token bytes at short context: 5.4963 GB core + local KV rings 0.16 GB ≈ 5.66 GB; global KV adds
32 KiB × context length.

| Bandwidth assumption | short-context ceiling | note |
|---|---:|---|
| 500 GB/s (measured sustained read) | **88 tok/s** | 91 tok/s core-only; 10.99 ms/token core (dense 5.46 + experts 3.68 + unembed 1.85 ms) |
| 480 GB/s (plan assumption) | **85 tok/s** | 87 tok/s core-only |
| 400 GB/s (realistic MoE gather/streaming efficiency) | **71 tok/s** | 73 tok/s core-only |
| 350 GB/s (pessimistic gather) | 62 tok/s | |

Compute is not the limit: 10.8 GFLOP/token at 15 TFLOPS = 0.72 ms vs ~11 ms memory → ~15× bandwidth-bound.
Adding ANE/CPU cannot raise the ceiling: they share DRAM; measured GPU read drops 510.4→384.9 GB/s (−24.6%)
while ANE streams weights [M]. Context decay (500 GB/s ceiling / 400 GB/s realistic): 4K 86/69, 16K 81/65,
64K 64/51, 128K 50/40, 175K 44/35 (KV=weights), 512K 22/18 tok/s.

Design targets (exact C-mode):
- Theoretical ceiling: **~88 tok/s** short context (5.66 GB/token @ 500 GB/s).
- Practical exact engine target: **65–80 tok/s** (75–90% of the 500 GB/s stream), plan estimate 74 tok/s [E].
- First correct run / B2-class baseline: **30–45 tok/s**; community M4 Max official-weights plain MLX
  39.3 tok/s (4K) / 36.1 (16K), llama.cpp 24–27 tok/s [S backfill]. Base has no MTP/DSpark head, so Instruct
  DSpark numbers (68.8–105 tok/s) do not transfer without a new drafter.
- FAST/lossy headroom: Q8 dense+unembed → 3.67 GB/token → ~136 tok/s ceiling; Q4 dense+unembed → 2.75 GB →
  ~182 tok/s ceiling; speculative decoding multiplies accepted tokens (community Instruct DSpark ~2.2× on
  M4 Max IQ4_NL), but adds drafter bandwidth; exact L2 speculative decode still pays draft+verify bandwidth.

## Prefill (compute-bound for chunk ≥ ~16 tokens)

Arithmetic intensity: 10.8 GFLOP/token × C / 5.5 GB weights per chunk ≈ 1.96·C FLOP/byte; ridge at
15 TFLOPS / 500 GB/s = 30 FLOP/byte → crossover **C ≈ 15 tokens**. Chunk ≥ 64–128 is firmly compute-bound;
C=1 is decode.

| Compute available | theoretical prefill ceiling | realistic design target |
|---|---:|---:|
| GPU only, 15 TFLOPS | **1,390 tok/s** | 700–1,000 tok/s (50–70% MMA util; plan guessed ~0.8k [E]) |
| GPU + CPU SME exact (15 + 8.2 f16 ≈ 23 TFLOPS) | ~2,130 tok/s | 1,000–1,500 tok/s with coarse chunked co-prefill |
| GPU + CPU SME + ANE (15 + 8.2 + ~10–14 ≈ 28–33 TFLOPS, ANE L4-only) | ~2,600–3,000 tok/s | 1,200–1,800 tok/s coarse pipelined, only if ANE-compatible dense subgraphs |
| Community observed (other Macs/llama.cpp) | — | M3 Max pp512 ~498 tok/s, M5 Max pp512 ~1052–1510, M3 Ultra ~726 [S] |

Design targets:
- Exact GPU-only: **700–1,000 tok/s** (upper bound 1.39k); first correct run 300–600 tok/s.
- Exact GPU+CPU-SME co-prefill (FusionML-style row split, token-identical tree): up to **1.15–1.38×** GPU-only
  (FusionML measured prefill 1.15–1.38×, TTFT 1.18–1.25× on Qwen2.5-7B); SME fp32/f16 accumulation order
  must match cspec (GAP-SME-03 open) or use L4/measured.
- L4 co-prefill with ANE: MacPaw co-prefill 2.3× lower TTFT on M4 Pro, NPUMoE 1.32–5.55× prefill speedup on
  M2 Ultra/Max MoE; for Inkling router topk/argmax are not ANE-supported and ANE fp16 accumulate is L4-only,
  so only dense static chunks can go to ANE; ANE startup ~0.12 ms Core ML floor / 0.2–0.27 ms e5rt per call.

## What to measure next to confirm bounds
- Real B2 baseline on this M4 Max (llama.cpp/MLX, Base or closest official weights) — GAP-PERF-01.
- Prefill chunk sweep C=16..4096 with GPU-only vs GPU+CPU-SME (L1-checked) and GPU+ANE dense chunks.
- Decode achieved DRAM efficiency on actual MoE gather vs streaming read; 10+ min thermal soak.
