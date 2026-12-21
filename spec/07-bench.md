# 07. Benchmarks and baselines

## Baselines
| Id | System | Role |
|---|---|---|
| B0 | ix-ref X64 (fp64 CPU) | accuracy yardstick (closest to exact ℝ) |
| B1 | ix-ref C (C-mode CPU) | bit-exact target for every kernel |
| B2 | llama.cpp and MLX ports, run locally | speed and accuracy to beat. The ggml-org GGUF is the instruct model; for Base use bartowski/Inkling-2-Mini-Base-GGUF or our own conversion (`--outtype auto` keeps native NVFP4). Stock llama.cpp Metal rejects FLASH_ATTN_EXT with the indexed bias, so long-context attention runs on CPU or unfused; record the build and whether PR #32808 is applied [S https://github.com/ggml-org/llama.cpp/pull/32808 ; ggml-metal-device.m L1880-1883 @7eac9b58 ; https://huggingface.co/api/models/bartowski/Inkling-2-Mini-Base-GGUF]. Also record whether NVFP4 experts ran on GPU (mainline Metal NVFP4 fell back to CPU) [S https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/7] |
| B3 | SGLang on a rented CUDA GPU (B200, fallback RTX PRO 6000) | numerics anchor only when pinned (optional, costs money). SGLang is not one anchor by default: same-server teacher-forced repeats differ by 0.015 mean abs dlogprob, a BF16 GEMM backend swap moves decode logprobs 0.175 mean (top-1 18/20), Marlin MoE is not covered by the deterministic flag. B3 must record `--enable-deterministic-inference`, attention/MoE/GEMM backends, GPU arch and page size; cross-arch runs are distinct anchors [S https://github.com/sgl-project/sglang/pull/57969 ; https://github.com/sgl-project/sglang/pull/53299 ; https://github.com/sgl-project/sglang/issues/48150] |

## Accuracy metrics
Per-site max/mean relative error vs B0; next-token KL; top-1 agreement; perplexity on a fixed corpus; routing-flip rate per visit; capability evals for FAST modes.

## Speed metrics
TTFT, time per output token, total latency, tokens/s, joules/token (IOReport), sustained vs burst, all over the workload grid in spec/05.

## Rules
- Paired, interleaved runs; n ≥ 5; report mean ± SE.
- Record machine fingerprint, thermal state, power source, display state.
- Every result links to its run manifest; no screenshot numbers.
- A speed claim without its accuracy label (ladder level) is invalid.
