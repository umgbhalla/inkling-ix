# Harness adapters for other models: what transfers, what it cost, how it is trained

Read 2026-12-23. Labels: [M] measured by me now, [S] source with URL, [E] estimate with arithmetic.
All benchmark scores are self-reported by the adapter makers. I reran none of them.

## Main points

1. The gain that repeats across model families is less work per solved task. More tasks solved is less certain.
2. Big accuracy gains came where the base was weak or limited: Qwen3.8-27B with thinking off, LFM3-1.7B, Nanbeige4.3-3B, and Inkling under a 1 hour limit. With thinking on and a large budget, accuracy is mostly level.
3. Pi-trained weights carried over to OpenCode and partly to Hermes on Qwen3.8-27B. Gains did not carry over reliably between reasoning efforts on Qwen4.
4. Harness-specific updates are nearly orthogonal on Qwen3.8 [S], and also on the six local Inkling adapters [M]. That permits a merge. It does not prove the merge scores well.

## Results by family

| Model | Harness | Accuracy, base to adapter | Work on tasks both solve | Source |
|---|---|---|---|---|
| Qwen3.8-27B, thinking off | pi | SWE-bench Pro hard-51 39.2 to 64.7; Terminal-Bench 2.1 39.5 to 55.8 | tokens 9.6k to 6.9k and 2.9k to 1.5k (medians) | [S1] |
| Qwen3.8-27B, thinking off | opencode | SWE 35.3 to 51.0; TB 46.4 to 52.4 | tool calls -72% and -53% | [S2] |
| Qwen3.8-27B, trained with thinking on | pi | SWE 74.5 to 76.5; TB 60.9 to 57.5, within noise | output tokens -34% and -19% | [S3] |
| Qwen4-35B-A3B, 3 efforts | pi | -4.5 to +1.6 points, all intervals include 0 | tokens -9 to -11% TB, -19 to -33% SWE | [S4] |
| Qwen4-35B-A3B, 3 efforts | opencode | -3.0 to +2.4 points, all intervals include 0 | tokens -30 to -45% TB, -24 to -34% SWE | [S5] |
| LFM2.5-24B-A2B | pi v2 | data tasks 83.2 to 85.9 (+2.7 +/- 4.6) | tool calls -20% | [S6] |
| LFM2.5-24B-A2B | opencode | data tasks 82.7 to 84.0 (+1.3 +/- 4.5) | tool calls -30% | [S7] |
| LFM2.5-24B-A2B | Claude Code | like the base; step 100 score under its own harness is still TODO on the card | small drift | [S8] |
| LFM3-1.7B | pi | data tasks 70.0 to 80.7 (+10.7 +/- 6.7) | tool calls -37% | [S9] |
| TwIL-8B, not trained as an agent | pi | 81.5 to 84.9 (+3.4 +/- 5.8) | tool calls -37% | [S10] |
| TwIL-8B | opencode | 77.3 to 76.7 (-0.7 +/- 6.3) | tool calls -32% | [S11] |
| Nanbeige4.3-3B | pi | TB +12.8 paired, p=0.027; SWE +7.8, p=0.42 | tokens -8% TB, -23% SWE | [S12] |
| Inkling-2-Mini | opencode | SWE 47.1 to 64.7, p=0.02; TB 56.1 to 57.3 | tokens -14% SWE, -30% TB | [S13] |
| Inkling-2-Mini | pi | TB avg@3 44.2 to 56.9 at 1 h; 58.1 to 61.0 at 4 h (not significant) | tokens -38% TB, -40% SWE | [S14] |

The LFM and TwIL data tasks are Kaggle-style questions, not software repairs. On 35 to 40 harder repository tasks those adapters are within noise of the base. Several cards picked the checkpoint on the same evaluation they report, and say the result is optimistic.

## What transfers

- Across harnesses, Qwen3.8 pi adapter: under OpenCode on Terminal-Bench 44.8 to 54.0, against 46.4 to 52.4 for OpenCode's own adapter. Under Hermes 46.3 to 56.1, about two thirds of the Hermes specialist gain. One attempt per task. [S15]
- Across reasoning efforts, Qwen4: gains at one effort did not reliably transfer. The authors' possible reason is that the chat template changes the effort sentence in the system prompt. The fix was joint training at low, high and xhigh. [S16]
- Across base-model derivatives: one user reports about 40% fewer output tokens and 30% less wall time with the OpenCode adapter on Swift-1.5 27B at Q4, no pass loss. One anecdote, but on a quantized base in llama.cpp. [S17]
- Out of domain: 300 AutomationBench tasks. Base 23.0, pi 27.0, opencode 25.3, merged 23.7, hermes 17.7. Authors call it noise except perhaps Hermes. [S15]
- Counter-evidence, small gains: a controlled Qwen3-8B study found multi-harness RL gains of only +0.48 and +0.77 points, no significant gain on an unseen harness, and a 7.13 point spread between harnesses. Its RL uses fixed replay data, unlike the online recipe here. [S18]
- Counter-evidence in the other direction: Harness Scaling reports that training over structured harness variation does generalize to unseen harnesses, better than one complex harness. [S19]
- Weights do not move between model families: each repo has its own base and tensor shapes. The recipe moves; the adapter does not.

## Merging

- Qwen3.8 super-adapter: concatenate three rank-32 adapters into rank 96, weight 1/2 each, no training. Cosine between updates 0.01 to 0.02. [S15]
- Mean over three harnesses on Terminal-Bench: base 43.3, weight 1/3 49.2, 1/2 52.5, 1 (plain sum) 50.0. The plain sum cut tool calls to 13.4 from 49.2, and pi fell to 40.2, near its base of 39.1. [S15]
- Thinking off: beats base on all six pairs (mean 39.5 to 49.0) but trails the specialist on four of six. Pi SWE: 46.0 against 64.0. Thinking on: mean 55.5 to 63.5. [S15][S20]
- The 1/2 weight was picked on Terminal-Bench, so those numbers are slightly optimistic. SWE-bench Pro was not used. [S20]
- pragmaticcs Qwen4 five-way merge: ranks 32 to 160, denoised core-space method. I found no evaluation section on its card. [S21]
- Averaging two checkpoints of one run does not always help: the fast-agent soup was published as "not recommended", -3.0 and -5.4 points at low and high. [S22]

### Local check on our six Inkling adapters [M]

Cosine of the full update B*A, over 96 A/B pairs per adapter, CPU, 2 threads. The common alpha/r factor cancels.

- Global cosine: 0.024 (opencode, hermes) to 0.056 (pi, hermes). Opencode with the others: 0.024 to 0.038.
- Mean over modules: 0.019 to 0.048. Largest single module: 0.271 (pi, hermes).
- Norm of B*A before alpha/r: pi 0.322, dsh 0.333, hermes 0.389, omp 0.401, opencode 0.409, codex 0.449.
- So the Qwen merge condition roughly holds, a little less cleanly. Scores of an Inkling merge are not tested here.
- Not covered by this check: the 12 looped layers apply each LoRA update three times per token, so the best merge weight may differ from 1/2.

## Training recipe

- The unmodified harness runs in a sandbox. A proxy records exact tokens. A verifier grades. TRL AsyncGRPO updates only the LoRA. 8 rollouts per task, rank 32, usually alpha 64. [S15][S23]
- Learning rate, Qwen3.8 sweep: 1e-5 barely moved, 1e-4 collapsed, 5e-5 rose and later became unstable; final 2e-5. [S15]
- Reward, Qwen3.8: verifier plus 0.1 tool bonus. Bonus 0.3 cost 5.3 points on held-out tasks in an earlier ablation. [S15][S24]
- Reward, Inkling opencode: verifier, plus 0.1 tool bonus, minus up to 0.2 for output length capped at 65,536 tokens. 989 tasks, step 180 of 200. [S13]
- Targets: attention plus MLP on Qwen3.8 and Nanbeige; all linear on LFM and TwIL; attention only with experts frozen on Qwen4 and Inkling. On Qwen4 only the 10 full-attention layers. [S23][S4]
- Task choice matters: about half the groups gave no signal on unfiltered Inkling tasks (53.4% and 45.5%), 23.2% after dropping always-solved and never-solved tasks. [S25]
- Checkpoint choice matters: Qwen4 step 120 lost 12.8 points, step 140 lost 0.4. Training curves alone did not show it. [S16]
- Harness settings can look like model faults: pi's hidden 16,384-token cap cut 17 of 89 rollouts and all failed; DeepSeek Harness compaction defaults timed out 41 of 86 attempts. [S25]
- What was learned, Qwen3.8 thinking off: about 160 visible tokens per turn against about 10. The authors call it a kind of reasoning leakage. This may shrink on a model that already thinks. [S1][S15]

## Cost

- Qwen3.8-27B: 2x B200 per harness; three runs, 598 steps, 78,114 samples, 167M trained tokens. No dollar or hour total found. [S15]
- Inkling opencode: 4x B300, about 7.5 min per step, 22 h to step 180. [S13]
- [E] 4 GPUs x 22 h = 88 GPU-hours. At the listed Hugging Face H200 price of $5.00 per GPU-hour [S26], 88 x 5 = $440. This is a stand-in price: I found no B200 or B300 entry in the public job hardware list. Sandboxes, failed runs, task building and evaluation are extra.
- Inkling pi: 4x B300, about 30 min per step late in training, step 100. No total given. [S14]
- Evaluation: nine LFM checkpoints, 1,350 sessions, one H200, under an hour, about $5. The authors estimate about $90 if each were merged and served alone. [S24]

### Training on a Mac [S27]

- LFM3-1.7B with pi on a 128 GB M4 Max: 400 main rollouts, 45 updates, 7.2 h, 35.464 GiB peak MLX memory. 72/150 to 100/150 tasks. Warmup (24 rollouts) and screening (376 attempts) are extra.
- Inkling-2-Mini with pi, 4-bit, M4 Max: 73 min 14 s for one group of only two rollouts.
- [E] At that speed the pi recipe's 8 rollouts per task would take about 4 x 73.2 = 293 min, or 4.9 h, per task group if time scales with rollouts. Full RL on Inkling is not practical on one Mac with that code.
- The same author lists MLX conversions of Inkling adapters for pi, codex and hermes; I saw no opencode one in the listing. [S28]

## What this means for the engine

- An adapter does not raise tokens/s. It can cut tokens per task.
- [E] Inkling opencode, Terminal-Bench tasks both solve: 19.1k to 13.3k output tokens [S13]. At the engine's 72 tokens/s (given): 5,800 / 72 = 81 s less writing per task. Reading time and LoRA overhead are not counted.
- First test: opencode adapter alone, at the model's default effort, OpenCode 2.2.7, base and adapter on the same tasks. Count tokens and tool calls first; they need fewer tasks than accuracy does.
- Second test: a rank-192 concatenation of all six, or rank 96 of three, at 1/3, 1/2 and 1. Watch for sessions that end too early.
- Check the quantized base. The cards measured vLLM serving; I found no Inkling card score on NVFP4 or MXFP8 weights in what I read.

## Not found or not checked

- No dollar cost for any full adapter run.
- No cross-harness or cross-effort test for the Inkling adapters in the pages I read.
- No direct test of adapters on looped layers. Nanbeige is called a "looped model" in the recipe README, so it is the closest relative to check next. [S23]
- The live dashboard's cost field did not load in a plain fetch.
- The Inkling opencode card has open TODO notes: split, reward terms, context and hardware were still to be confirmed by its authors.
- I read the abstracts of S18 and S19, not the full papers (S18 introduction too).

## Sources

- S1 https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted
- S2 https://huggingface.co/harness-hub/Qwen3.8-27B-opencode-adapted (scores as given in S15)
- S3 https://huggingface.co/harness-hub/Qwen3.8-27B-think-pi-adapted
- S4 https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted
- S5 https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted
- S6 https://huggingface.co/harness-hub/LFM2.5-24B-A2B-pi-v2
- S7 https://huggingface.co/harness-hub/LFM2.5-24B-A2B-opencode
- S8 https://huggingface.co/harness-hub/LFM2.5-24B-A2B-claude-code
- S9 https://huggingface.co/harness-hub/LFM3-1.7B-pi
- S10 https://huggingface.co/harness-hub/TwIL-8B-pi
- S11 https://huggingface.co/harness-hub/TwIL-8B-opencode
- S12 https://huggingface.co/harness-hub/Nanbeige4.3-3B-pi-adapted
- S13 https://huggingface.co/harness-hub/Inkling-2-Mini-opencode-adapted
- S14 https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted
- S15 https://huggingface.co/blog/harness-adapters-at-scale
- S16 https://huggingface.co/blog/qwen4-harness-adapters
- S17 https://huggingface.co/harness-hub/Qwen3.8-27B-opencode-adapted-GGUF/discussions/2
- S18 https://arxiv.org/abs/2609.04518
- S19 https://arxiv.org/abs/2610.29458
- S20 https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter
- S21 https://huggingface.co/pragmaticcs/Qwen4-35B-A3B-Pi-Hermes-OpenCode-Codex-OMP-Merged-SuperAdapter
- S22 https://huggingface.co/harness-hub/Qwen4-35B-A3B-fast-agent-ptc-adapted
- S23 https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/README.md
- S24 https://huggingface.co/blog/harness-hub/harness-adapters (0.3 bonus ablation: https://harness-hub-harness-adapters-rl.hf.space/)
- S25 https://huggingface.co/blog/harness-adapters-for-all
- S26 https://huggingface.co/docs/hub/jobs-pricing
- S27 https://github.com/brendanboyle87/local-apple-harness-adapter
- S28 https://huggingface.co/brendanboyle
