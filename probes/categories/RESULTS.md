# Speed per kind of text

Inkling-2-Mini Instruct with the RedHatAI drafter, and copying of repeated text, on the M4 Max. 24 kinds of text, up to 256 new tokens per run, temperature 0. All numbers are measured [M] unless marked [E].

- **The engine has one speed.** Without guessing, 36 runs over all 24 kinds had a middle speed of 71.7 tokens/s (63.5 to 73.0).
- **Guessing adds a different gain per kind**, because the drafter is right more often on some texts. Tokens per step explain nearly all of the speed (correlation 0.965 over 392 runs).
- **Guessing never changed the text:** 36 of 36 runs gave the same tokens with and without it.

"Think" asks the model for effort 0.9, "direct" for effort 0. "Questions" counts the runs used. The range shows how much the speed moves when the questions are drawn again.

## Think

| Kind of text | Questions | Tokens per step | Guesses kept | Tokens/s | 95% range |
|---|---:|---:|---:|---:|---:|
| math-telugu | 6 | 5.98 | 74% | 162 | 155 to 171 |
| math_reasoning | 10 | 5.67 | 76% | 161 | 152 to 171 |
| math | 10 | 5.28 | 77% | 160 | 145 to 177 |
| math-500 | 6 | 4.30 | 71% | 140 | 127 to 157 |
| extraction | 10 | 4.69 | 71% | 138 | 126 to 153 |
| math-german | 6 | 4.54 | 66% | 137 | 127 to 151 |
| coding | 10 | 4.02 | 69% | 131 | 117 to 149 |
| math-japanese | 6 | 4.32 | 61% | 127 | 117 to 138 |
| math-chinese | 6 | 4.16 | 61% | 127 | 110 to 144 |
| code-js | 6 | 3.96 | 67% | 127 | 115 to 143 |
| code-python | 6 | 3.88 | 68% | 126 | 114 to 142 |
| translation | 10 | 4.01 | 63% | 125 | 120 to 131 |
| json | 6 | 4.07 | 72% | 124 | 106 to 142 |
| rag | 10 | 4.28 | 73% | 120 | 109 to 136 |
| reasoning | 10 | 3.41 | 62% | 115 | 109 to 122 |
| code-rust | 6 | 3.26 | 63% | 111 | 101 to 126 |
| writing | 10 | 2.99 | 64% | 108 | 99 to 119 |
| qa | 10 | 2.97 | 62% | 107 | 99 to 115 |
| instructions | 6 | 2.85 | 66% | 106 | 99 to 113 |
| tools | 6 | 3.62 | 67% | 105 | 91 to 127 |
| summarization | 10 | 3.47 | 58% | 103 | 97 to 109 |
| roleplay | 10 | 2.72 | 60% | 100 | 93 to 106 |
| stem | 10 | 2.70 | 56% | 99 | 93 to 107 |
| humanities | 10 | 2.55 | 58% | 95 | 93 to 98 |
| **all** | 196 | 3.63 | 66% | 119 | |

## Direct

| Kind of text | Questions | Tokens per step | Guesses kept | Tokens/s | 95% range |
|---|---:|---:|---:|---:|---:|
| math-telugu | 6 | 5.77 | 73% | 160 | 146 to 178 |
| math_reasoning | 10 | 5.35 | 75% | 155 | 145 to 164 |
| math | 10 | 5.07 | 72% | 151 | 140 to 163 |
| code-python | 6 | 4.98 | 78% | 150 | 134 to 170 |
| code-js | 6 | 4.58 | 72% | 141 | 130 to 153 |
| math-500 | 6 | 4.28 | 67% | 137 | 124 to 154 |
| extraction | 10 | 4.56 | 72% | 137 | 125 to 153 |
| math-german | 6 | 4.46 | 66% | 133 | 126 to 140 |
| math-chinese | 6 | 4.33 | 64% | 131 | 116 to 152 |
| code-rust | 6 | 4.09 | 68% | 130 | 118 to 146 |
| json | 6 | 4.37 | 73% | 129 | 116 to 142 |
| translation | 10 | 3.97 | 64% | 125 | 119 to 131 |
| math-japanese | 6 | 3.78 | 59% | 117 | 108 to 128 |
| coding | 10 | 3.27 | 65% | 115 | 106 to 127 |
| rag | 10 | 3.81 | 70% | 110 | 98 to 126 |
| reasoning | 10 | 3.23 | 61% | 110 | 103 to 118 |
| qa | 10 | 3.00 | 59% | 105 | 96 to 113 |
| writing | 10 | 2.74 | 61% | 100 | 95 to 108 |
| summarization | 10 | 3.40 | 58% | 100 | 93 to 108 |
| instructions | 6 | 2.59 | 59% | 97 | 89 to 103 |
| tools | 6 | 3.14 | 61% | 96 | 87 to 108 |
| roleplay | 10 | 2.56 | 57% | 95 | 91 to 102 |
| stem | 10 | 2.54 | 54% | 95 | 90 to 101 |
| humanities | 10 | 2.47 | 55% | 92 | 90 to 96 |
| **all** | 196 | 3.50 | 64% | 115 | |

With only 6 to 10 questions per kind, neighbours in these tables are not reliably different.

## Temperature

The same questions, thinking, one seed:

| T | Runs | Tokens per step | Guesses kept | Tokens/s |
|---|---:|---:|---:|---:|
| 0 | 26 | 3.50 | 66% | 117 |
| 0.7 | 26 | 3.12 | 62% | 109 |
| 1.0 | 26 | 2.94 | 70% | 110 |

## Repeats

28 runs were done twice under clean conditions. All 28 gave the same tokens. The speed differed by 0.7% in the middle; 26 pairs stayed within 1.5%. The two others are runs without guessing:

- extraction-135: 64.4 against 70.8 tokens/s, at full GPU clock. The middle token took 14.24 ms, the average 15.53, so a few tokens stalled. The cause is not known.
- reasoning-109: 70.4 against 72.1 tokens/s, with the clock slightly down.

In one pair the drafter kept one guess fewer. The text was still the same.

## Left out

The first series had 8 runs with a low clock or another disturbance. They were repeated and replaced. The tables above leave out 12 more runs, 11 of them second runs of the repeat test:

- 4 that the harness did not mark clean.
- 8 in which the Mac held the GPU clock down. The rule looks at the clock (middle below 1,450 MHz after the first busy second), never at the speed.

In 67 used runs the monitor saw too few busy seconds to check the clock. Details on the clock: [GPU-SLOW-PHASES](../results/GPU-SLOW-PHASES.md).

## The Mac during the runs

Watched once per second. These are the 1222 seconds in which a run kept the GPU busy:

| | Middle | Highest |
|---|---:|---:|
| GPU temperature | 76 °C | 97 °C |
| CPU temperature | 56 °C | 73 °C |
| Power of the whole Mac | 65 W | 148 W |
| Memory in use | 35 GB | 45 GB |

The battery stayed between 75% and 80%. macOS reported its normal heat state or the one above it, never a higher one.
Another program used the GPU for some minutes in between. The runs waited for it, and its seconds are not in this table. It did not disturb the speeds. In the first series, 25 runs within 3 minutes of it took 0.2% longer than their steps predict, the other 457 took 0.05% longer, and single runs scatter by about 1%.

## Where the questions come from

13 kinds are from Spec-Bench, 10 questions each. The others have 6 each: HumanEval (Python), MultiPL-E (Rust, JavaScript), MATH-500, IFEval (instructions), json-mode-eval, Hermes function calling (tools) and MGSM (math in German, Chinese, Japanese, Telugu).
They were chosen by a hash of their number before any speed was seen. Only the first turn is used.

Every run, without its text and with the replaced ones marked: [runs.jsonl](runs.jsonl). Scripts: `prompts.py` and `more.py` choose, `run.py` measures, `monitor.py` watches the Mac, `report.py` makes the tables.
