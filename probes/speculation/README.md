# probes/speculation

acceptance.py runs the published DFlash2 drafter (ref/ixref/dflash2.py) on dumped features and counts accepted drafts.
Features come from `engine/build/ix features`, or from ref/run.py --dump.

## Result, 2026-12-22 [M]
Text written greedily by the model itself, 100 new tokens per prompt, tokens gained per target step (max 8):

| Model | Code | Prose | Both |
|---|---|---|---|
| Instruct | 5.90 | 2.30 | 4.29 |
| **Base** | **3.45** | **1.54** | **2.59** |

- The port is validated: Instruct lands inside the publisher's 3.9-5.0 [S].
- The drafter was made for Instruct. On Base the first slot is accepted 55% of the time, against 78%.
- Human-written story text, not model output: Base 1.54, Instruct 2.07.
- Small sample: two prompts per model, 234 positions.

## What it means
Always drafting 7 tokens loses time. Choosing the length per step from the drafter's own confidence wins on code and about breaks even on prose.

## Which policy, 2026-12-22
policy.py drafts 7 tokens at each of 1,592 positions in 8 texts Base wrote itself (greedy, 200 tokens each) [M]. policy_sim.py replays decoding [E]
with GPU step costs measured by probes/chunk-mm/steps.swift [M]: 1 to 6 tokens 15.1, 20.9, 25.3, 29.0, 32.3, 36.4 ms, 8 tokens 42.0 ms.

| tok/s [E] | py | c | js | story | news | wiki | math | qa | mean |
|---|---|---|---|---|---|---|---|---|---|
| no drafting | 66 | 66 | 66 | 66 | 66 | 66 | 66 | 66 | 66.2 |
| always 7, drafter 3 ms | 53 | 61 | 61 | 33 | 56 | 53 | 46 | 40 | 48.1 |
| length by confidence, pause when losing, 3 ms | 78 | 84 | 79 | 65 | 81 | 69 | 66 | 66 | 72.8 |
| same, 2 ms | 79 | 83 | 80 | 66 | 79 | 70 | 66 | 66 | 72.9 |
| perfect length, 3 ms | 97 | 105 | 106 | 72 | 100 | 96 | 88 | 81 | 91.6 |

- The confidence can be trusted: 0.9 and above is right 88% of the time, 0.5 to 0.7 45%, 0.3 to 0.5 30% [M].
- The replay leaves out CPU time between steps, 2 to 4 ms when a step cannot be encoded ahead [M]. The host must hide it behind the drafter.
- The confidence table for each text comes from the other seven.

## In the engine, 2026-12-22
engine/Drafter.swift runs the drafter on the GPU: 3.2 ms for 7 guesses [M], against 8.3 ms before its shortlist used a rank-512 stand-in for
the output head [M]. On four texts it keeps the same number of guesses as ref/ixref/dflash2.py at 97.5% of positions or more [M]. Tokens are the same with and without it in every run so far.

The first eight texts were kind. 13 more, not used for any setting, gave this [E, replay with 3.3 ms per call and 0.9 ms of CPU per round]:

| Texts | Without | With | Range |
|---|---|---|---|
| 8 first texts and 10 fresh ones | 67.1 tok/s | 70.1 | 61 to 84 |
| 10 fresh ones only | 67.1 | 68.1 | 63 to 84 |
| perfect length, 13 fresh | 67.1 | 94.8 | |

- Three fresh texts repeat themselves. Copy drafting already covers those, so they are left out of the first two rows.
- The confidence holds on fresh text: predicted 0.89, seen 0.90 in the top class, and no class is off by more than 0.08 [M].
- So the length choice is fine and the drafter is the limit. It was trained for Instruct. On Base it is about break-even, and stays off unless
  IX_DRAFTER names its file. Training it on Base is the next step that could pay.
- Real runs on one C and one Python text: 67.0 -> 71.2 and 75.5, 66.9 -> 76.5 and 76.1 tok/s [M]. Both are among the first eight.
- Later the same day, C text: 69.0 and 87.2 with, 68.4 and 68.7 without [M]. The spread shows how much single runs can mislead here.
- A bug could change tokens: ids of steps encoded ahead shared 16 slots and could be overwritten. Found by ix-astra in review, never seen in a
  run, fixed (each step owns its ids) and tested in engine/tests/prompt_ids.swift.

## Wide steps, 2026-12-22
width.py replays steps of 1 to 100 tokens on the 21 texts, with guesses as a line or as a tree. Which guesses are right is measured, step costs are estimates.
A tree of 100 keeps 1.58 tokens per step from the text so far, and 2.48 with the drafter's recorded guesses [E]. The step costs 6.5 single steps, so wide trees lose on ordinary text.
Choosing the width by chance: about 73 tok/s with either source, against 66 without guesses. The best text, a dialogue that repeats itself, reaches 252. The [table](../../GOAL.md) is in GOAL.md.

## Two ideas that lose, 2026-12-23
**Chained drafts screened by loop 1** ([OmegaLoop](https://arxiv.org/abs/2612.35519), [LoopMax](https://arxiv.org/abs/2612.11533)). chain_bound.py simulates it on the step costs in Draft.swift [E].
If loop 1 judged every guess right it would give +9 to +36%. With loop 1 agreeing on 92% of right guesses and fixing 60% of wrong ones, about what was seen overall (88%, 444 of 504 [M]), it gives -8 to +4%.
Loop 1 with the final layers is 24 of 48 visits, half a check. The 92 and 60% were assumed, not measured. The drafter would also lack most of its inputs for the second block, which the simulation ignores.

**Two published drafters, check the more promising line.** two_drafters.py replays 1,960 positions of 5 Instruct texts [E], with 1.5 ms outside the GPU per round.

| Drafts | tok/s [E] | |
|---|---:|---:|
| RedHatAI alone | 104.2 | |
| incoai alone | 101.6 | -2.6% |
| both, by confidence | 93.9 | -9.9% |
| both, agreement raises trust | 96.5 | -7.4% |

The better line of the two keeps 4.61 tokens per check against 4.18 [M], but the second draft costs 3.3 ms and confidence does not find the better line often enough.
The step table in Draft.swift dates from Base. Using the Instruct table instead changes the result by 0.1% [E], so it can stay.
