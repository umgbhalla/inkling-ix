# GAP-PERF-01 — llama.cpp / MLX / transformers feasibility on M4 Max (no 19.5 GB download) [M+S]

**Status: partial** (availability and blockers documented; no tok/s/TTFT measurements because no Base weights downloaded and MLX PR unmerged/Base untested; no benchmarks run per instruction).

## Availability [M/S]
- **llama.cpp**: local Homebrew 1.2.0 (build 13368, commit 7b923e60a) has Inkling 2 and inkling2_loop model code (`strings libllama-common.1.2.0.dylib`: `llama_model_inkling2`, `llama_model_inkling2_loop`), `src/models/inkling2.cpp` + `inkling2-loop.cpp` support fixed 3-pass loop with per-visit cache. Public GGUF repo `ggml-org/Inkling-2-Mini-GGUF` has BF16 (52.2 GB), NVFP4 (17.6 GB, preserves NVFP4 experts layers0-19, rest Q8_0), IQ4_NL, Q8_0 — **all from instruct `thinkingmachines/Inkling-2-Mini`**, not Base. `ggml-org` model card shows `llama serve -hf ggml-org/Inkling-2-Mini-GGUF:NVFP4`; conversion script supports `Inkling2LoopForConditionalGeneration` and Base metadata (skips mtp/visual).
- **MLX**: `ml-explore/mlx-lm` PR #2086 open/unmerged (head `jundot/mlx-lm@7768808`, updated 2026-12-18); supports only `thinkingmachines/Inkling-2-Mini` per PR; benchmark numbers reported on M3 Ultra 512GB (32 tok/s gen), not this Mac. Community `mlx-community/Inkling-2-Mini-oQ4e-mtp` exists (oMLX 0.8.1, instruct, quantized). Base not validated.
- **HF transformers**: 5.27.1 ships built-in `inkling2_loop` CPU-capable reference (tiny synthetic forward verified), so a CPU/PyTorch reference baseline can be run without custom code, but 26.4B full weights not downloaded.
- **No Base GGUF/MLX artifact found** in local search; Base is 19.5 GB FP4/MXFP8 mixed original; serving on 32 GB Mac requires conversion/dequant or quantized GGUF (~18-52 GB); disk budget/host memory may be blocker (~325 GB free stated in plan, not re-measured).

## Commands once weights/conversion are approved
- llama.cpp instruct smoke (downloads ~17.6 GB GGUF): `llama-cli -hf ggml-org/Inkling-2-Mini-GGUF:NVFP4 -p "The capital of France is" -n 32`.
- Convert Base locally (downloads 19.5 GB): `python convert_hf_to_gguf.py /path/to/Inkling-2-Mini-Base --outfile Inkling-2-Mini-Base-BF16.gguf` (from llama.cpp repo at commit 7b923e60a; conversion/inkling2.py skips visual/mtp; text backbone only); then `llama-cli -m Inkling-2-Mini-Base-BF16.gguf -p ... -n 32`. Note conversion dequantizes NVFP4/MXFP8 to BF16 unless GUESSED/NVFP4 GGUF path selected (`_preserve_nvfp4`).
- MLX PR path (no merged main support): checkout `jundot/mlx-lm@7768808` and `mlx_lm.generate --model <local or converted MLX model> -p "..."`; Base untested.
- HF transformers reference (downloads weights only when approved): `transformers` 5.27.1, `AutoTokenizer.from_pretrained(path)`, `Inkling2LoopForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16)`; no trust_remote_code.
- To measure tok/s/TTFT: run each baseline over context lengths (e.g. 128/1K/4K/16K) with fixed prompts, 3 reps, display on/off recorded, using a converted Base GGUF/MLX artifact or instruct for comparison.

## What remains
- User/coordinator approval to download 19.5 GB Base or a ~17 GB GGUF, then run measured grid (T-BENCH B2 packets) and compare logits/3-pass correctness between llama.cpp, MLX, Transformers, SGLang on GPU.
