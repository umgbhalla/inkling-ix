# 01. Model

Full equations: [refmath.md](refmath.md) (from SGLang PR sgl-project/sglang#51926 @ ffc106df).
Errata and resolved ambiguities are tracked in docs/research/PLAN_FINAL.md §2 and must be folded into refmath.md before kernels are written.

## Shape facts [S config.json]

| Item | Value |
|---|---|
| Params | 26.4B total, 3.4B active per single pass, 5.4B with 3 passes |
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
| Dense storage | bf16 (attention, gates, controllers, router, unembed) |
| Vocab | 201024 padded, 200058 real; final logit softcap 30 |
| Special | eos 199999, pad 199998, no chat template (Base) |
| Vision | 23-layer ViT present; out of scope for v1 |

## Per-token decode bytes [M headers, E times]

| Item | Bytes |
|---|---|
| Dense weights, 48 visits | ≈ 2.72 GB |
| Experts, top-8 per visit | ≈ 1.84 GB |
| Unembed | ≈ 0.92 GB |
| Global KV | 32 KB × context length (bf16) |
| Local KV rings | ≈ 0.16 GB (fixed past 1K context) |

Exact-mode bf16 decode ceiling ≈ 5.6 GB/token → ~74 tok/s at short context [E].
KV read equals weight read near ~175K context [E].

## State per sequence

| State | Size | Owner |
|---|---|---|
| Global KV | 8 visits × 8 heads × 128 × 2 (K,V) per token | runtime/kv |
| Local KV rings | 40 visits × 1024 positions | runtime/kv |
| Short-conv state | 3 rows per conv per visit | runtime/kv |
| Loop message bank | per pass, per token, in-flight only | model |
