# Super-adapters: how made, how they score

Labels: [M] measured by me 2026-12-23, [S] from source, [E] estimate.

## Sources
- Card: https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter (commit a7300a2a) and its adapter_config.json
- Blog: https://huggingface.co/blog/harness-adapters-at-scale
- Raw per-task grades: https://huggingface.co/buckets/harness-hub/harness-adapters-trajectories (README, manifest.csv, 48 Qwen run files)
- Inkling merge: https://huggingface.co/pragmaticcs/Inkling-2-Mini-Pi-Hermes-OpenCode-Codex-OMP-Merged-SuperAdapter
- Folded Inkling GGUF: https://huggingface.co/pragmaticcs/Inkling-2-Mini-GSQ-RCO-Pi-Hermes-OpenCode-Codex-OMP-Merged-SuperAdapter-GGUF
- Qwen4 sibling by the same author: https://huggingface.co/pragmaticcs/Qwen4-35B-A3B-Pi-Hermes-OpenCode-Codex-OMP-Merged-SuperAdapter

## 1. harness-hub Qwen3.8-27B super-adapter: recipe
- Parents: pi step 160, Hermes step 160, OpenCode step 150. Each r 32, alpha 64, on q,k,v,o AND gate,up,down. Trained with thinking off. [S card]
- Merge: PEFT combination_type="cat". Stack A, stack B, times 1/2. Result r 96, alpha 192, applies 1/2*(pi+hermes+opencode). No training. [S card, config]
- No merge script found. The formula is enough: I rebuilt 3 of 256 matrices from the public parents and the relative error was 0.0. [M]
- Cosine between parents 0.01-0.02 [S]. In my 3 matrices -0.013 to 0.033. [M]
- Weight choice, Terminal-Bench 2.1, 89 tasks, one attempt, STEP-120 parents [S blog]:

| weight | pi | hermes | opencode | all | tool calls per task |
|---|---|---|---|---|---|
| base | 39.1 | 46.0 | 44.8 | 43.3 | 49.2 |
| 1/3 | 49.4 | 51.2 | 47.1 | 49.2 | 35.6 |
| 1/2 | 48.8 | 53.5 | 55.2 | 52.5 | 25.9 |
| 1 | 40.2 | 62.8 | 47.1 | 50.0 | 13.4 |

No interval is given for this table. The gap 1/2 vs 1/3 is 3.3 points.

## 2. Scores against the specialist parents
The card gives intervals only against the base. I computed the ones against the parents from the raw grades. My base comparisons reproduce the card rows (71/34, 67/37), and 35/55 p=0.045 matches the card too.
Row interval: paired normal 95%. Pooled interval: bootstrap over tasks (a task keeps its three harness results together), mean of six cells.

Thinking OFF, super (1/2) minus specialist [M]:

| cell | n | super | specialist | diff | won/lost | p |
|---|---|---|---|---|---|---|
| SBP pi | 50 | 46.0 | 64.0 | -18.0 +-14.5 | 3/12 | 0.035 |
| SBP hermes | 51 | 47.1 | 43.1 | +3.9 +-13.4 | 7/5 | 0.77 |
| SBP opencode | 51 | 45.1 | 51.0 | -5.9 +-13.9 | 5/8 | 0.58 |
| TB pi | 86 | 47.7 | 55.8 | -8.1 +-9.8 | 6/13 | 0.17 |
| TB hermes | 85 | 55.3 | 58.8 | -3.5 +-9.5 | 7/10 | 0.63 |
| TB opencode | 83 | 51.8 | 51.8 | 0.0 +-8.9 | 7/7 | 1 |
| all six | | | | -5.3 [-10.3, -0.2] | 35/55 | 0.045 |

Thinking ON, super (1/2) minus specialist [M]:

| cell | n | super | specialist | diff | won/lost | p |
|---|---|---|---|---|---|---|
| SBP pi | 51 | 74.5 | 74.5 | 0.0 +-12.3 | 5/5 | 1 |
| SBP hermes | 51 | 60.8 | 51.0 | +9.8 +-11.3 | 7/2 | 0.18 |
| SBP opencode | 51 | 66.7 | 54.9 | +11.8 +-13.0 | 9/3 | 0.15 |
| TB pi | 84 | 58.3 | 57.1 | +1.2 +-9.1 | 8/7 | 1 |
| TB hermes | 87 | 64.4 | 58.6 | +5.7 +-8.7 | 10/5 | 0.30 |
| TB opencode | 87 | 57.5 | 55.2 | +2.3 +-9.1 | 9/7 | 0.80 |
| all six | | | | +5.1 [+0.5, +9.7] | 48/29 | 0.040 |

Caution: the specialists were trained with thinking off. With thinking on they are not clearly above base: +2.9 [-2.5, +8.2]. [M]
The sign test pools three harnesses on the same tasks, so its p is a little too confident. I made many comparisons and did no correction. p near 0.04 is weak.

## 3. Unpublished in the card: other weights on the RELEASED checkpoints
The bucket holds final-third (1/3 each) and final-pi1 (pi 1, others 1/2), thinking off. The card and blog do not report these scores. [M from raw grades]

| merge | vs base, mean of six | vs specialist, mean of six |
|---|---|---|
| 1/2 each (released) | +9.4 [+3.9, +14.8] | -5.3 [-10.3, -0.2] |
| 1/3 each | +13.2 [+7.8, +18.3] | -1.9 [-6.8, +3.0] |
| pi 1, others 1/2 | +11.8 [+6.2, +17.4] | -3.5 [-7.9, +1.0] |
| own specialist | +15.2 [+10.1, +20.2] | 0 |

1/3 vs 1/2 directly: +3.7 [-1.3, +8.6], 45 won 31 lost, p=0.14. Not proven better. So 1/2 is not shown to be the best weight.
Raising pi to 1 did not repair pi: SBP pi 47.1 vs 64.7, -17.6 +-13.1. The pi loss is interference, not only dilution (inference).
Median tool calls, SBP opencode: base 90, specialist 20, 1/3 44, 1/2 20, pi1 18. Higher weight means shorter runs, not better ones. [M]

## 4. pragmaticcs Inkling-2-Mini merge
- Five parents: pi, hermes, codex, opencode, omp. dsh is left out. Weight 0.2 each. [S]
- Method name core_pico_swudi: (1) half-strength norm balancing (eta 0.5), (2) core-space projection, (3) SWUDI ridge solve (gamma 2.0), (4) damping of crowded output directions (alpha 0.35), (5) common plus residual subspace for truncated ranks, (6) spectral tempering (cap 0.20), (7) norm matched to the mean parent norm. float64 on CPU. No data, no training. [S]
- Ranks 16, 32, 64, 96, 128, 160; r 160 is not truncated. alpha = 2r. bf16 r160 is 134 MB; r32 is 27 MB. [S]
- Folded GGUF: r160 added to BF16 attention weights, attention kept as F32, experts from the ISTA-DASLab GSQ-RCO quant. 12.9 and 12.1 GB. [S]
- Scores: NONE. No benchmark, no comparison to parents, no interval, no merge script on the three cards; no repo with it among the author's 7 public GitHub repos. Card says only "intended to work across".
- Advice on card: reasoning effort high. [S]

Measured on the files [M]:
- Tensor names and 96 matrices match our local vLLM-named adapters.
- Parent norms: pi 0.645, hermes 0.777, codex 0.897, opencode 0.819, omp 0.801, dsh 0.666. Pairwise global cosine 0.024-0.056. Per matrix, five parents: mean 0.031, range -0.104 to 0.271.
- r160 norm 0.784. A plain average of five would be 0.379, a 1/2 sum 0.948.
- Best single-weight-per-parent fit: pi 0.41, hermes 0.38, codex 0.36, opencode 0.38, omp 0.37. That explains 84.1% of its energy. So it acts roughly like a concat at about 0.38 each, not 0.2.
- OpenCode part kept (projection): 0.42 of the full OpenCode update. Cosine to it 0.44.
- r32: 79.5% explained, OpenCode projection 0.39, cosine to r160 0.950. So r32 keeps most of r160 at one fifth of the size.

## 5. What this means for us
- Only one published adapter merge has scores against its parents. It is on Qwen, three parents, attention plus MLP. Inkling adapters are attention only and the middle layers run three times. Transfer is untested.
- For OpenCode alone, the single OpenCode adapter is the safe pick. It has a score: 47.1 to 64.7, +17.6 +-13.1, one attempt on 51 tasks. [S https://huggingface.co/harness-hub/Inkling-2-Mini-opencode-adapted]
- Most Inkling parents show small accuracy gains, so a merge has little accuracy to keep; shorter runs are the larger effect.
- Folding any merge into the weights adds no work per token. At runtime, r160 costs five times the LoRA multiplies of r32. [E: 160/32]
- Merge candidates for a cheap test: plain concat at 1/3 and 1/2, and the public r32/r160.
- Size of test needed: 51 single-attempt tasks give about +-13 to 15 points; that cannot separate merges that differ by 4.

## Gaps
- No merge script for either. No third-party score of either found in 8 searches.
- One attempt per task everywhere; no run-to-run noise measured for the Qwen merges.
- Hermes specialist thinking-off trajectories on SBP mostly lost; grades remain. [S bucket README]
- SWE-bench Pro was used to pick the pi and OpenCode specialist checkpoints, so specialist scores may be a little high. [S specialist cards]

Files: read-super-adapter-pair.py, -geo.py, -verify-concat.py, -output.txt. Only grades and counts were taken from benchmark logs; no solutions kept.
