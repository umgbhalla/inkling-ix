# 07. Benchmarks and baselines

## Baselines
| Id | System | Role |
|---|---|---|
| B0 | ix-ref X64 (fp64 CPU) | accuracy yardstick (closest to exact ℝ) |
| B1 | ix-ref C (C-mode CPU) | bit-exact target for every kernel |
| B2 | llama.cpp (ggml-org GGUF) and MLX ports, run locally | speed and accuracy to beat |
| B3 | SGLang on a rented CUDA GPU (B200, fallback RTX PRO 6000) | official numerics anchor (optional, costs money) |

## Accuracy metrics
Per-site max/mean relative error vs B0; next-token KL; top-1 agreement; perplexity on a fixed corpus; routing-flip rate per visit; capability evals for FAST modes.

## Speed metrics
TTFT, time per output token, total latency, tokens/s, joules/token (IOReport), sustained vs burst, all over the workload grid in spec/05.

## Rules
- Paired, interleaved runs; n ≥ 5; report mean ± SE.
- Record machine fingerprint, thermal state, power source, display state.
- Every result links to its run manifest; no screenshot numbers.
- A speed claim without its accuracy label (ladder level) is invalid.
