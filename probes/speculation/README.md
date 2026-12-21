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
An 8-token step reads about 29 experts per layer instead of 8 [M, REAL-ACTIVATIONS.md], so it costs clearly more than one normal step.
Base prose at 1.54 would probably lose time. Base code could gain. So drafting must switch itself on and off by recent acceptance,
or the drafter must be fine-tuned on Base. Neither exists yet.
