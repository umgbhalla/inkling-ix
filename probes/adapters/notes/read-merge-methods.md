# Combining LoRA adapters: reader notes (2026-12-23)

Labels: [M] measured by me now. [S] source, URL given. [E] estimate, arithmetic given.
Papers were read as full-text PDF extracts, by targeted sections and tables, not every page. No model was run. No merged adapter was tested for quality.

## Bottom line
1. Plain weighted sum is the baseline to beat. The closest test (five RL LoRA experts, rank 32) puts it first. TIES and DARE applied to the LoRA factors are worse.
2. The scale matters more than the merge rule. Averaging (1/N) dilutes. Weight 1 can change behaviour (long output, thinking leakage).
3. The six local adapters share almost the same A matrix. Their sum fits in rank 32 with 3.6% error. No rank-96 or rank-192 adapter is needed.
4. A merge is a convenience, not a gain over the right specialist. In the Qwen3.8 super-adapter, specialists win pooled with thinking off.
5. Keep the merged LoRA separate from NVFP4/MXFP8 weights. Folding a small delta back into a 4-bit grid can delete it.

## Local measurements on the six adapters [M]
Scripts: read-merge-methods_geom.py and read-merge-methods_rank.py, same folder. CPU, 2 threads, low priority. Delta = 2 * B * A (alpha 64 / rank 32).

| Quantity | Value |
|---|---|
| Modules | 96 (24 layers x q,k,v,o) |
| Total delta norm: pi, opencode, hermes, codex, omp, dsh | 0.645, 0.819, 0.777, 0.897, 0.801, 0.666 |
| Pairwise cosine of full deltas | 0.024 to 0.056 |
| Mean cosine by kind | q 0.017, k 0.014, v 0.055, o 0.057 |
| Cosine between raw A matrices | mean 0.9993, min 0.9968 |
| A row-space overlap (1 = same space) | 0.998 to 0.999; random floor 0.010 to 0.014 |
| B column-space overlap | q 0.044, k 0.087, v 0.061, o 0.042; random floors 0.010, 0.031, 0.031, 0.014 |
| Sum of six, cut to rank 32 | relative error 3.6%, worst module 6.6% |
| Sum of six, rank 64 / 16 / 8 | 0.8% / 40.6% / 57.6% |
| Sum of pi+opencode+hermes, rank 32 | 3.1% |
| (sum of B) * (mean of A) against exact sum of six | 4.5% error |
| Norm: sum of six / three at half weight / mean single | 2.049 / 0.672 / 0.767 |

Reading:
- A looks like one shared seeded start that training barely moved. The seed itself is an inference; the near-equality is measured.
- All six adapters read the same 32 input directions in each module. They differ in B, the output side. So input-side separation (OSRM, SLR null directions) has little room here [inference].
- Low cosine here comes from B. It does not mean the adapters fire on different inputs.
- Weight that gives the six-way sum the mean single norm: 0.767 / 2.049 = 0.37 [E].
- LoRA cost at rank 32: 32 * ((2304+3072)*2 + (2304+1024)*2) = 557,056 multiplies per layer run; x 48 = 26.7 million per token [E]. Rank 96 is 3x, rank 192 is 6x.
- PEFT "linear" trap: it sums sqrt(weight)-scaled A and B, then multiplies. With equal A it gives about N times the intended weight: (sum sqrt(w)B_i)(N sqrt(w)A) = N*w*(sum B_i)A [E, from code]. Use cat or svd, or mean(A) with weighted sum(B).

## Evidence for RL-trained adapters
### Closest match: arXiv 2608.27409 [S]
https://arxiv.org/abs/2608.27409 . Five domains, GRPO-type RL, rank-32 LoRA and full-parameter experts, Qwen3 4B and 8B. Table 6, LoRA merges, average score:

| Method | 4B | 8B |
|---|---|---|
| Base | 57.0 | 42.0 |
| Own-domain LoRA experts | 63.7 | 53.5 |
| Average | 59.1 | 44.8 |
| Task arithmetic, 0.6 | 62.7 | 52.8 |
| Concat | 62.3 | 52.0 |
| SVD to rank 32 | 62.1 | 51.5 |
| DARE-TA | 60.9 | 48.3 |
| TIES | 59.0 | 45.0 |

- On LoRA experts, TIES and DARE were applied to A and B directly. On full weights DARE-TA was as good as TA (63.8 / 54.2).
- Scale on 8B, full task arithmetic: mean response 2,042 tokens at 0.3 to 7,334 at 1.0. Responses leaking a reasoning trace: about 0% to about 66%.
- Domains, not harnesses. No agent coding test.

### Super-adapter (Qwen3.8-27B) [S]
https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter . Concat of three, half weight each, rank 96. Cosines 0.01 to 0.02 per layer. Weights 1/3, 1/2, 1 were compared on Terminal-Bench 2.1 with older step-120 adapters, so those scores are slightly optimistic (their words).
- Thinking off: beats base (71 solved / 34 lost). Specialists beat it, pooled 35 / 55, p = 0.045. pi SWE-bench Pro 64.0 specialist, 46.0 merged.
- Thinking on: beats base pooled, 67 / 37, p = 0.004. Most single rows are inside noise. One attempt per task. The specialists were not compared with thinking on in that table.

### Merge against joint RL on agents: arXiv 2607.16062 [S]
https://arxiv.org/abs/2607.16062 . Two Qwen3-8B rank-16 LoRA specialists, AppWorld, 168 tasks. TIES 14.3, RAM+ 15.5, joint 16.1, specialists 12.5 and 13.7, base 6.6. No pair of RL models differs significantly. Cosine 0.06 to 0.10. A null result at low power, not proof of equality. It says RAM has little to act on with LoRA, because a LoRA delta is dense.

### RL merging is easier: arXiv 2607.22039 (ICLR 2026) [S]
https://arxiv.org/abs/2607.22039 . Five tasks, Llama-3.1-8B. Average drop: SFT 18 to 22%, RL 7.1 to 17%. RL with plain averaging still lost 56% on puzzles.

### RL merging is harder: arXiv 2606.18521 (KDD 2026) [S]
https://arxiv.org/abs/2606.18521 . Pairs of 7B math RL models by different groups. Every standard merge fell below the mean of the parents, by 2 to 32 points. Its own method also fell in most cells. The SFT pair gained.

### Agent behaviour can vanish: BACAM, arXiv 2610.04966 [S]
https://arxiv.org/abs/2610.04966 . Four agent experts per backbone, mostly RL (the Llama tool expert is SFT). Qwen2.5-7B: tool expert 30%; every weight-space merge 0 to 2%; WebShop 78% falls to at most 39.4%. Llama-3.1-8B: tool 51% falls to 0% in every such merge. BACAM recovers with rollouts and optimised gates, so it is not a file-only merge. Independent experts from different groups.

### RL-specific methods disagree
- RAM (ACL 2026), https://arxiv.org/abs/2601.13572 : RAM+ 66.55, DARE+TA 63.33, TA 58.28. Full models, sparse updates.
- ResMerge, https://arxiv.org/abs/2606.02252 : the top singular direction and the rest both carry skill. Gain over TA +2.42, +1.79, +1.64 in three groups. Warns against trusting top directions only.
- PSA (NeurIPS 2026), https://arxiv.org/abs/2612.03299 : merges drift back to base at the tokens that matter. PSA-G 62.01, TIES 59.05, RAM+ 57.02, TA 53.59. Needs 128 calibration queries per expert and rollouts.
- RAM leads in its own paper, trails TIES in PSA, trails TSV and WUDI in BACAM. So rankings do not transfer.

## General LoRA merge methods (mostly SFT)
- Task arithmetic: https://arxiv.org/abs/2212.04089 . TIES: https://arxiv.org/abs/2306.01708 . DARE: https://arxiv.org/abs/2311.03099 (its 90%+ dropping is a claim about SFT deltas).
- KnOTS, https://arxiv.org/abs/2410.19735 : aligns by SVD, then merges. Six Llama3-8B adapters: 92.9 against 90.0 for TIES, 90.2 for TA. With equal A, one side is already aligned [inference].
- LoRA-LEGO, https://arxiv.org/abs/2409.16167 : clusters rank pieces. Llama2-7B 62.21 against 58.30 TIES; on 13B only 70.27 against 69.61. Classification tasks.
- LoraHub, https://arxiv.org/abs/2307.13269 : searches weights on a few examples of a new task. Average run 34.7, best run 41.2, single retrieved LoRA 31.7. The paper says it does not surpass in-context learning. Coefficient search on noisy agent runs would be costly [inference].
- OSRM, https://arxiv.org/abs/2505.22934 : sets A orthogonal to other tasks before training. Not for finished adapters as designed.
- DO-Merging, https://arxiv.org/abs/2505.15875 : splits size and direction; norm spread hurts. Local norms spread only 1.39x (0.897/0.645) [M].
- Pico, https://arxiv.org/abs/2604.16826 : conflict sits in B. TA 40.9 to 44.3 average. KnOTS and Core Space did not help TA there (both 40.9 or lower).
- Compress-then-Merge (ICML 2026), https://arxiv.org/abs/2606.03723 : fixes post-merge SVD loss. Not needed at rank 32 here, since that loss is 3.6% [M].
- SLR-Merge, https://arxiv.org/abs/2612.16644 : 12 tasks; needs prompts and short self-made answers. Out-of-domain GSM8K on 7B fell from 89.2 to about 22 uncompressed. Even good merges can damage untrained skills.
- Shared-A repo, https://github.com/yuhaoliuepfl/shared-LoRA (preprint not out): shared start of A lets factors be averaged; cross-task rank-16 69.6% against 64.1% for independent A. CLIP only.
- Prompt format can hide interference, https://arxiv.org/abs/2608.09490 : same prompts, contrast +6.9 falls to +0.3 in the training template, +12.5 in an untrained chat template.
- Audit, https://arxiv.org/abs/2611.10684 : naive merge of four: GSM8K -10.5, HumanEval -18.3; at 0.5 weight GSM8K within one standard error of base. Check base version and delta norm first.
- NVFP4 folding, https://arxiv.org/abs/2609.04526 : 93.0 to 55.6 on Llama-8B Banking77, up to 39 points lost. Runtime LoRA cost there: 5.6% prefill, 24% decode, one run.

## Existing merge for this model
https://huggingface.co/pragmaticcs/Inkling-2-Mini-Pi-Hermes-OpenCode-Codex-OMP-Merged-SuperAdapter . Five adapters, ranks 16 to 160, chain of Core Space, SWUDI, Pico, Iso-CTS, then norm matching. I found no benchmark result on its card. For a plain sum, ranks above 32 add little; I did not inspect its files.

## What failure looks like
| Sign | Likely cause | Source |
|---|---|---|
| Scores drift to base | weight too low, dilution | 2608.27409, 2612.03299 |
| Output gets longer, thinking leaks | weight too high | 2608.27409 |
| Tool calls stop working, reward tasks near 0 | lost agent format | 2610.04966 |
| One harness loses its gain, mean looks fine | uneven interference | super-adapter card (pi) |
| Untrained skills drop | off-domain activation | 2612.16644, 2611.10684 |
| Adapter has no effect | folded into 4-bit weights | 2609.04526 |

## Suggested test order (not run)
1. Build rank-32 merges: mean(A), weighted sum(B). Weights 1/6, 0.37, 0.5, 1. Also a three-way pi+opencode+hermes at 0.5.
2. Gate cheaply per harness prompt: next-token KL to that harness's specialist and to base, valid tool-call rate, output length, thinking leakage.
3. Only then run agent tasks, paired, against base AND the matching specialist.
4. Try Pico-style B damping only if the plain sum fails the gate. TIES/DARE on factors last.
5. For one harness, load its specialist. Swapping is small: 53 MB per file.

## Gaps
- No published controlled merge of these six adapters with scores found.
- No paper found on same-task, different-harness RL LoRA merges beyond the super-adapter card.
- No paper found on merging where layers are looped with shared weights. A merge error is applied three times in the middle 12 layers; the effect is unknown.
- No paper found on RL LoRAs with near-equal A.
- The super-adapter blog page returned almost no text; I used the card.
