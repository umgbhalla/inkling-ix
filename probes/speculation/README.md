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
