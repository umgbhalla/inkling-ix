# 01. Model

Full equations: [refmath.md](refmath.md) (from SGLang PR sgl-project/sglang#51926 @ ffc106df).
Errata and resolved ambiguities are tracked in docs/research/PLAN_FINAL.md §2 and must be folded into refmath.md before kernels are written.

## Shape facts [S config.json]

| Item | Value |
|---|---|
| Params | 26.4B total (source conflict: Unsloth-mirrored model card says 26.2B; Unsloth docs say 26.4B; recount from the safetensors header) [S https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/raw/main/README.md L111-113 ; https://unsloth.ai/docs/models/inkling-2-mini.md], 3.4B active per single pass, 5.4B with 3 passes |
| Physical layers | 24; layers 6..17 looped 3 times → 48 visits |
| is_varloop | false (Base must run exactly 3 passes, per-pass KV) |
| Hidden | 2304 |
| Attention | 24 q heads, 8 kv heads, head_dim 128 |
| Local / global | global = 5, 11, 17, 23; others SWA 1024 |
| Attention extras | relative-position bias (d_rel 16, extent 1024), learned sink, output gate, q/k/rel L2 clip, k/v short conv (kernel 4), log-length scaling on global layers |
| Attention residuals | depth-wise attention over 4 blocks of 6 layers |
| Loop messages | keep/gain controllers (rank 64) for attn, k, v, mlp; cross-pass queries |
| MoE | 128 experts, top-8, sigmoid router + bias, route_scale 8, intermediate 1152, gate softcap 4, up softcap 25 |
| Expert storage | NVFP4 layers 0–19, MXFP8 layers 20–23 |
| Dense storage | bf16 weights (attention, gates, controllers, router, unembed), except F32 attn_res/mlp/cross-pass queries and gate.bias (~0.99 MB total; 154 F32 tensors) [M header] |
| Vocab | 201024 padded, 200058 real; final logit softcap 30 |
| Context | Base model_max_length 524288 (512K) [S config/README]; Instruct is 1M |
| Special | eos 199999, pad 199998, no chat template (Base) |
| Vision | 23-layer ViT present; out of scope for v1 |

## Per-token decode bytes [M header, recomputed; see probes/results/PERF-03.md]

| Item | Bytes |
|---|---|
| Dense weights, 48 visits (controllers read only p>=1) | 2,730,577,920 B (2.7306 GB) |
| Experts, top-8 per visit, 48 visits | 1,839,368,982 B (1.8394 GB: 1,576,602,390 NVFP4 + 262,766,592 MXFP8) |
| Unembed, full BF16[201024,2304] | 926,318,592 B (0.9263 GB; real-vocab rows 921,867,264 B) |
| **Total core bytes/token** | **5,496,265,494 B (5.4963 GB / 5.119 GiB)** |
| Global KV | 32 KB × context length (bf16) |
| Local KV rings | ≈ 0.16 GB (fixed past 1K context) |

C-mode decode (bf16 dense/unembed + NVFP4/MXFP8 experts) byte ceiling ≈ 5.50 GB/token → ~74 tok/s at short
context at 480 GB/s [E arithmetic; not measured]. KV read equals weight read near ~175K context [E].

## State per sequence

| State | Size | Owner |
|---|---|---|
| Global KV | 8 visits × 8 heads × 128 × 2 (K,V) per token | runtime/kv |
| Local KV rings | 40 visits × 1024 positions | runtime/kv |
| Short-conv state | 3 rows per conv per visit | runtime/kv |
| Loop message bank | per pass, per token, in-flight only | model |
