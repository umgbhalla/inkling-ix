# Beyond 100 tokens per second: what others have done

Web research, 2026-12-22: 7 scouts, then a check of 15 key sources, then a ranking. No runs of our own. [S] unless marked.
The ranking was written before the replay of wide guesses and before the split expert kernel. Where they differ, [GOAL.md](../../GOAL.md) counts.

## The 211.8 tok/s post on X

[luw2026](https://x.com/luw2026/status/2131399789736800506), M4 Max 48 GB, self-reported, no code found. Read through Grok.

- 211.8 tok/s is the mean of 10 prompts with a 4-bit table format and a tree of 8 guesses. 9 of 10 prompts passed. The table lookup moved into 2 KB of on-chip shared memory.
- With the published 4-bit expert format and the same tree: 167.7 tok/s, 10 of 10 passed.
- 2,097 prompt tokens per second **by skipping low-weight experts**, all but the last 64 tokens. The author puts the lossless limit near 1,400 and measures 13.88 TFLOPS as the half-precision peak.
- Skipping the third loop gave 240 tok/s and broken text in 3 to 4 of 4 prompts.

## Ranking

**Short answer:** 1,000 tok/s is reachable for prompts, for long copied text, and as a total over about 64 to 100 answers at once. It is not reachable for one stream of ordinary prose. There the realistic end point is about 85 to 110 tok/s.

I ran nothing new. I read your repo's own notes because they settle several scouted ideas. Tags: [M] measured in your repo, [S] published source, [E] my arithmetic.

### What your engine measures, against the step costs you gave

| Tokens in step | GPU ms [M] | In single steps | Speed if all are kept [E] |
|---:|---:|---:|---:|
| 1 | about 14.5 | 1 | 69 |
| 2 | 20.2 | 1.4 | 99 |
| 4 | 27.7 | 1.9 | 144 |
| 8 | 37 to 41 | 2.6 to 2.8 | 195 to 215 |
| 16 | 75 | 5.2 | 213 |
| 29 | 108 | 7.4 | 268 |
| 256 (prompt chunk) | about 595 (from 430 tok/s) | 41 | 430 |

- **Steps of 9 to 32 tokens are the weak spot.** 16 tokens go no faster per token than 8. Your byte table puts 16 tokens at 12.6 GB, about 25 ms, against 75 ms measured.
- **Prompts use about 24% of peak arithmetic.** That is 430 x 8.8 billion operations = 3.8 of 15.6 TFLOPS.
- **Plain decoding cannot pass about 100.** It reads 5.03 GB per token at about 500 GB/s, so 99 tok/s even if perfect. You are at 69%. Two public ports of this model report 66 to 67%.

### Break-even rule for guessing [E]

- Each extra guess costs about 3.7 ms and saves 14.5 ms if right, so it must be right more than about 26% of the time.
- The first guess costs about 5.1 ms, so it needs about 35%.
- With DFlash2's own 3.3 ms and about 1 ms of CPU, the first guess needs about 62 to 65%. On Base it is right 55% of the time [M]. That is why it only breaks even.

### Ideas, by expected gain per effort

**1. Allow much longer copy steps (now capped at 28 guesses)**
- **Estimate:** 268 -> about 400 tok/s inside long copied runs, using today's prompt kernels. A 29-token step gives 268 and a 256-token chunk gives 430. No gain on fresh text.
- **Needs:** a larger cache margin, and the DraftLoop proof extended beyond 29 tokens.
- **Kill test:** time steps of 64 and 128 tokens with all output heads on. Stop if 128 stays under 320 tok/s. Also count how often copied runs exceed 64 tokens in your real texts.
- **Sources:** `spec/18-moonshots.md`, `engine/Draft.swift`; [llama.cpp 48 to 64 token drafts](https://github.com/ggml-org/llama.cpp/issues/33299): 3.01x on plain code, 0.98x when the same task is wrapped in JSON.

**2. Fix the kernels for 9 to 32 tokens**
- **Estimate:** 16 tokens from 75 to about 45 ms gives 355 tok/s if all are kept. 29 tokens from 108 to about 60 ms gives 480. Both targets are still well above the byte limit. This helps copying and several answers at once.
- **Kill test:** profile one 16-token step by stage. Stop if no stage takes more than twice its byte time.
- **Sources:** `packets/E-FULL-STEP.md`; [PR 29869](https://github.com/ggml-org/llama.cpp/pull/29869): 8 dense rows in 0.22 of the old time, M3 Ultra. Expect less on experts: [PR 30047](https://github.com/ggml-org/llama.cpp/pull/30047) had mixed results.

**3. Prompt reading from 430 to 1,000 tok/s**
- **Estimate:** 1,000 needs 8.8 TFLOPS, 56% of peak. The same chip already reads 1,036 to 1,040 tok/s at 4K on this model's Instruct version [S]. Dense llama.cpp reaches about 76 to 80% of peak [E from S].
- **Why it matters twice:** it is also the ceiling for copy mode.
- **Kill test:** run the dense and expert chunk kernels alone at 256 and 512 tokens. If either stays under 50% of peak with your fixed sum order, 1,000 is out of reach in exact mode.
- **Sources:** [tomascupr](https://github.com/tomascupr/inkling-mini-mac-longctx), [llama.cpp 4167](https://github.com/ggml-org/llama.cpp/discussions/4167), [MLX 4567](https://github.com/ml-explore/mlx/pull/4567) (group rows by expert).

**4. Close the single-token gap**
- **Estimate:** the gap is about 4.4 ms (14.5 against 10.1). Closing half gives 12.3 ms, or 81 tok/s. Closing all gives 99. This helps every workload.
- **Where to look:** the 15 ms is GPU time, so host delays are not the main cause. Suspect barriers, small dependent dispatches and one-row expert reads.
- **Kill test:** replay one token's exact reads in the same dispatch layout, with no arithmetic. If that alone takes more than 13 ms, fusing kernels cannot give much.
- **Sources:** `spec/19-compounding.md`; [nedcut](https://github.com/nedcut/inkling2-mini-mac) (fused layers, same tokens); [MLX 4509](https://github.com/ml-explore/mlx/issues/4509).

**5. A free guesser from Base's own runner-up tokens, used only when confident**
- **Estimate:** about +10% on prose, 69 -> 76. This assumes a quarter of positions have a guess that is right 80% of the time: 1.2 tokens per 15.8 ms. That share is a guess.
- **Why it could beat DFlash2:** it has almost no cost, so it needs 35% rather than about 62%. Use chains of 1 to 3, not the paper's 80-node tree, which costs about 6 steps for 2.7 tokens.
- **Kill test:** replay it on the 21 saved Base texts. This needs logged runner-ups but no engine change. Stop if under 10% of positions clear 50%.
- **Sources:** [Token Recycling](https://arxiv.org/html/2408.08696v3), `probes/speculation/README.md`.

**6. Try the other published drafters on Base**
- **Estimate:** DFlash2 gives 70.1 against 67.1 tok/s on non-repeating texts (replay). Perfect length choice would give about 95 on fresh ones. A better match or a better stop signal lands between, perhaps 75 to 80. Drafter agreement is a possible stop signal, but running two costs more.
- **Kill test:** score DSpark, Intuit and Red Hat offline on saved features. Stop if none gets the first guess right at least 65% of the time.
- **Sources:** [Intuit](https://huggingface.co/intuit/Inkling-2-Mini-dspark), [Red Hat](https://huggingface.co/RedHatAI/Inkling-2-Mini-speculator.dflash2), [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2). All were made for Instruct.

**7. Several answers in one step**
- **Estimate:** 8 answers give at most about 200 tok/s in total today, less in practice because separate answers share fewer experts. By your step costs, 32 answers take 60 ms, or 533. 100 answers take 65 ms of memory time, but about 94 ms of arithmetic at 60% of peak, so about 1,060 in total and 11 per answer.
- **Depends on:** ideas 2 and 3.
- **Kill test:** count distinct experts for 32 unrelated texts from saved routes. Stop if it is far above the 79 of 128 that Cohere measured.
- **Sources:** [Cohere](https://cohere.com/blog/mixture-of-experts-models-get-more-from-speculative-decoding), [moe-lab](https://github.com/Tigerly1/moe-lab) (32 streams, 352 tok/s, M4 Pro, not exact).

**8. Pack the 16-bit dense weights into 12 bits, losslessly**
- **Estimate:** 5.03 -> 4.41 GB lifts the ceiling from 99 to 113 tok/s. It is the only idea here that raises the plain ceiling.
- **Status:** already tried. It took 0.90, 1.15 and 1.15 times the raw kernel's time, so it was not adopted. High effort.
- **Kill test:** one new decoder design in repeated cold sweeps. Stop unless it is at or below 0.92 every time.
- **Sources:** `probes/results/WEIGHT-ENTROPY.md`, `spec/18-moonshots.md`, [NWC](https://github.com/parda21/NWC).

### Which combination passes 100 for one stream [E]

| Text | Today | Half the gap closed (4) + DFlash2 | Whole gap closed + DFlash2 |
|---|---:|---:|---:|
| Copied or repeating | 81 to 166 [M] | already past 100 on some prompts | higher still with 1 and 2 |
| Code | about 80 (replay) | about 96 | about 114 |
| Fresh prose | about 70 (replay) | about 84 | about 99 |

Adding idea 8, if it ever works, puts prose near 110. Idea 5 could add a few percent, but it overlaps with DFlash2, so do not add the gains together.

Instruct weights would be easier: DFlash2 keeps 4.29 tokens per step there [M], roughly 100 tok/s on average. That is a different model, so it does not meet your goal.

### What 1,000 takes

- **Prompts:** 56% of peak arithmetic. Hard engineering, but shown on this chip.
- **Repetitive text:** steps of about 128 tokens at 60% of peak (120 ms), with nearly every guess right. At one miss per 100 tokens, a step keeps about 72, so about 600 tok/s. At one miss per 1,000, about 1,000.
- **Several answers:** 64 to 100 at once, as a total only.
- **One stream of prose:** no known route. A step takes at least 10 ms, so you would need 10 kept tokens even if guesses were free. An 8-token step takes 20 to 28 ms at best and can yield only 8. A 100-token step needs 65 or more kept. DFlash2 keeps 1.54 on Base prose. Published trained drafters keep about 3 on prose.

### Already dead, do not spend time

- **Entropy coding the experts:** your codes hold 3.97 bits of information per 4 bits [M].
- **Self-drafting with fewer loops:** one draft token costs about 0.58 of a full step.
- **Self-drafting with fewer experts:** experts are only about 1.8 GB of 5.0, so half the experts still reads about 80%.
- **Neural Engine alongside the GPU for decoding:** GPU reads fall from 510 to 385 GB/s [M].
- **Wide guess trees on prose:** most branches fall below the 26% rule.

### What nobody seems to have done

"Not found" here means in these sources, not proof of absence.

1. Exact copy steps of 100 or more tokens on a 30B expert model on a Mac, with whole-run speed. The widest found is 48 to 64.
2. A measured curve of kept tokens at widths of 64 to 128 on ordinary prose, for any training-free method.
3. A training-free runner-up guesser on a looped expert model, or on any Base model with an Instruct-only drafter.
4. One scheduler that fills each step from copied text, free guesses, a drafter and other answers, ranking each token by its chance of being kept per millisecond added. The parts exist; the exact combination was not found.
5. The same bits at every step width from 1 to 256, backed by machine-checked proofs, at 50% or more of peak arithmetic. You have the first part tested and partly proved. The speed is missing.

**Do first:** the 64 and 128 token timing (1), the 16-token stage profile (2) and the read-only replay (4). They decide most of this list without building a new kernel.
