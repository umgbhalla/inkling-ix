# Harness adapter cards for Inkling-2-Mini: reading notes

Labels: [M] computed by me now from public per-task files. [S] stated by the source. [E] my estimate, arithmetic given.
"Sign test" is the exact two-sided test on tasks that flipped. All sources read 2026-12-23.

## Short answer

- No Inkling card tests its adapter in a harness it was not trained for. Spheron says so outright. The closest evidence is on Qwen3.8-27B.
- Efficiency gains (fewer output tokens on tasks both solve) are the steady result. Single accuracy gains mostly sit within noise.
- Clear accuracy results: pi on Terminal-Bench 2.1 at 1 h (not at 4 h), and codex avg@3 on SWE-bench Pro. OpenCode SWE-bench Pro passes its own test, but on one attempt per task.

## Sources

- pi https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted | opencode https://huggingface.co/harness-hub/Inkling-2-Mini-opencode-adapted | hermes https://huggingface.co/harness-hub/Inkling-2-Mini-hermes-adapted
- codex https://huggingface.co/harness-hub/Inkling-2-Mini-codex-adapted | omp https://huggingface.co/harness-hub/Inkling-2-Mini-omp-adapted | dsh https://huggingface.co/harness-hub/Inkling-2-Mini-dsh-adapted
- pi preview (effort none) https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-preview
- spheron https://huggingface.co/spheron/Inkling-2-Mini-opencode-adapted ; study https://www.spheron.network/research/inkling-2-mini-opencode-adapter/
- nakranivaibhav https://huggingface.co/nakranivaibhav/Inkling-2-Mini-opencode-rl
- recipe https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Inkling-2-Mini/index.md
- write-ups https://huggingface.co/blog/harness-adapters-at-scale (Qwen3.8), https://huggingface.co/blog/harness-adapters-for-all (six Inkling harnesses; read by keyword passages, not in full), https://huggingface.co/blog/qwen4-harness-adapters (keyword passages)

## Training [S]

All: LoRA r32, lr 2e-5 unless noted, 8 rollouts per task. harness-hub: TRL AsyncGRPO, alpha 64, attention q/k/v/o, 4x B300, temperature 1.0, effort high.

| Adapter | Harness version | Tasks | Bonus on solved rollouts | Steps |
|---|---|---|---|---|
| pi | 1.7.0 | 1,431 (531 coding, 900 cyber) | +0.1*clip(1-calls/30,0,1) -0.2*min(1,tokens/65536) | 100 |
| opencode | 2.2.7 | 989 filtered | same | 180 of 200 |
| hermes | 0.22.6 | same family, count not given | +0.1*clip(1-calls/15,0,1); card lists no length penalty | 180 |
| codex | 0.172.0 | 989 filtered | same as pi | 200 |
| omp | 19.3.0 | 989 filtered | same as pi | 180 of 200 |
| dsh | 0.2.2-rc.1 | 989 filtered | same as pi | 140 |
| pi preview | pi | 750 scale800 + 300 TermGrade | tool bonus | 200, effort none |
| spheron | opencode 2.2.7 | same 1,050 | tool bonus 0.1, budget 30, no length penalty | 70, effort none, temp 0.8, 8x H200 |
| nakranivaibhav | opencode 1.19.6 | 2,571 hard multi-file tasks, 1,372 repos | tool budget 80, length penalty 0.2 | 100, lr 4e-5 then 2e-5, alpha 32, includes experts and lm_head, 64k context |

Base reward is the task verifier, 0 or 1. Filtered = the pi list minus tasks the pi run always solved. Coding = SWE-smith Python/Go and Tasksmith; cyber = Cedar and OpenFGA authorization.
The recipe says vLLM serves the quantized checkpoint while the trainer trains the BF16-dequantized model.

## Accuracy (SBP = SWE-bench Pro hard 51, 2 h; TB = Terminal-Bench 2.1, 1 h unless noted)

Intervals are the cards' 95% paired intervals [S]. Sign p for harness-hub rows: opencode SBP is stated by the card; the rest are [M], computed from the cards' won/lost counts, or from raw files where marked raw.

| Adapter | Test | Base -> adapter | Diff | Won/lost | Sign p | Reading |
|---|---|---|---|---|---|---|
| pi | TB avg@3 | 44.2 -> 56.9 | +12.7 +-6.4 | | | clear, reproduced from raw |
| pi | TB pass@3 | 56.2 -> 70.8 | +14.6 +-8.0 | 14/1 raw | 0.001 | clear |
| pi | TB avg@3, 4 h | 58.1 -> 61.0 | +3.0 +-4.7 | | | noise |
| pi | TB avg@3, 256k, 4 h | 57.3 -> 56.2 | -1.1 +-5.5 | | | noise |
| pi | SBP, 1 attempt | 66.7 -> 70.6 | +3.9 +-14.5 | 8/6 raw | 0.79 | noise |
| opencode | SBP pass@1 | 47.1 -> 64.7 | +17.6 +-13.1 | 11/2 | 0.02 | passes alone; one attempt |
| opencode | TB pass@1 (82 tasks) | 56.1 -> 57.3 | +1.2 +-7.2 | 5/4 | 1.0 | noise |
| hermes | SBP pass@3 | 72.0 -> 84.0 | +12.0 +-10.7 | 7/1 | 0.070 | borderline: interval yes, sign test no |
| hermes | SBP avg@3 | 59.5 -> 64.1 | +4.6 +-8.4 | | | noise |
| hermes | TB pass@3 | 69.8 -> 73.3 | +3.5 +-7.6 | 7/4 | 0.55 | noise |
| hermes | TB avg@3 | 60.9 -> 60.9 | 0.0 +-6.2 | | | none |
| codex | SBP pass@3 | 66.0 -> 74.0 | +8.0 +-12.3 | 7/3 | 0.34 | noise |
| codex | SBP avg@3 | 46.7 -> 60.7 | +14.0 +-9.9 | | | clear by interval |
| codex | TB avg@3 (79 tasks) | 54.0 -> 55.3 | +1.3 +-5.2 | | | noise |
| omp | SBP pass@3 | 78.0 -> 84.0 | +6.0 +-13.0 | 7/4 | 0.55 | noise |
| omp | SBP avg@3 | 63.4 -> 68.0 | +4.6 +-9.9 | | | noise |
| omp | TB pass@3 (71 tasks) | 69.0 -> 71.8 | +2.8 +-7.8 | 5/3 | 0.73 | noise |
| dsh | SBP pass@1 | 66.0 -> 68.0 | +2.0 +-11.9 | 5/4 | 1.0 | noise |
| dsh | TB pass@1 | 50.6 -> 51.7 | +1.1 +-8.8 | 8/7 | 1.0 | noise |
| pi preview | SBP / TB | 70.6 -> 74.5 / 54.0 -> 56.3 | +3.9 +-10.9 / +2.3 +-7.8 | | | noise |
| spheron | TB (89) | 38.2 -> 43.8 | +5.6 +-9.0 | 11/6 | 0.332 | noise, reproduced from raw |
| spheron | TB, 49 tasks not used for selection | 38.8 -> 42.9 | +4.1 +-12.6 | 6/4 | 0.754 | noise |
| spheron | SWE-rebench (45 valid) | 77.8 -> 73.3 | -4.4 +-10.6 | 2/4 | 0.688 | noise, points down |
| nakranivaibhav | SBP, 2 seeds | 37.25 -> 48.04 | +10.8 | | P(>base) 0.9954 | likely real; method of P not explained |
| nakranivaibhav | DeepSWE v1.1, 2 seeds | 3.54 -> 9.29 | +5.8 | | P 0.9987 | likely real, low absolute rate |
| nakranivaibhav | SWE-bench Verified, 2 seeds | 64.4 -> 65.2 | +0.8 | | P 0.7751 | noise |

### Checks on noise

- [M] pi raw files: two base runs of the same model on TB (1 h) already differ on 13 to 15 of 89 tasks. One attempt per task is a noisy instrument.
- [E] Pooling won/lost on SBP over the six high-effort adapters: 45 won, 20 lost, sign p = 0.003. This mixes pass@1 with pass@3 and reuses the same 51 tasks, so p is too optimistic. It suggests a real average gain without proving any single row.
- [E] Pooling TB without pi and codex (opencode, hermes, omp, dsh): 25 won, 18 lost, p = 0.36. No sign of a general TB gain.
- [E] opencode SBP p = 0.022 times six harnesses = 0.13. It does not survive a simple correction for picking the best of six.
- [M] pi raw timeouts at 1 h: base 124, adapter 67 of 267. Matches the card. The 1 h gain is largely a speed gain.
- [M] pi 4 h files give 57.3 -> 60.3 avg@3 and pass@3 +1.1 +-6.6 (5 won, 4 lost), counting ungraded as failed. The card says 58.1 -> 61.0 and pass@3 +3.4 +-7.3. I did not resolve the gap. Both say "not significant".

## Work per solved task (tasks both solve, adapter vs base) [S]

| Adapter | SBP calls / tokens / time | TB calls / tokens / time |
|---|---|---|
| pi | -33% / -40% (13 tasks) / median 74 -> 40 min | -22% / -38% (33 tasks, 4 h) / -40% (1 h) |
| opencode | 0% / -14% [-23,-3] / -12% (22 tasks) | -19% / -30% [-45,-13] / -28% (42 tasks) |
| hermes | -25% / -37% / -27% (18) | -22% / -40% / -18% (34) |
| codex | -16% / -33% / -22% (13; time 10) | -27% / -44% / not compared (31) |
| omp | -31% / -45% / -34% (19) | -13% / -41% / -3%, noise (27) |
| dsh | -8%, noise / -15% / -23% (29) | -3%, noise / -20% [-37,+2], borderline / -11%, noise (37) |

Times are from their GPU servers and sandboxes. They do not predict times on a Mac.

Spheron: its 3.7x to 4.4x token cut is against the base at effort HIGH. Against the base at the same effort (none), tokens on the 28 shared solves go UP: median 4,654.5 -> 5,089 and mean 9,653 -> 11,263 [M]. The card table shows the medians; the headline does not.

## Failures and warnings [S]

- pi: no more capable when time is unlimited. Terminal-Bench 4.1 subset (10 tasks): 10.0 -> 10.0, and 10.0 -> 6.7 with the larger budget.
- opencode: web search was left on by mistake in training. A hidden note in the card says split, reward and hardware were assumed from sister runs; the later recipe lists an opencode preset with the same values. 24 of 27 failed base attempts, and 15 of 18 failed adapter attempts, ran out of context or turns.
- opencode was tested with websearch, webfetch, task and question OFF. A normal OpenCode setup with subagents is outside what was tested.
- hermes: some TB solves followed online lookups of task material. Counting them as failures, TB pass@3 is 69.8 for both.
- hermes and omp: sometimes refuse a TB XSS filter task that the base works on.
- omp: checkpoint 180 was picked on SBP itself (160: 80.0, 180: 84.0, 200: 78.0; base 78.0). Its 84.0 is therefore optimistic.
- spheron: step 70 chosen on 40 of the 89 TB tasks; later steps got worse (45.0 -> 37.5 on those 40).
- dsh: harness default compaction broke early runs (41 of 86 attempts timed out) until fixed (harness-adapters-for-all).
- All six harness-hub cards: contamination checked after the fact, not excluded by design. GGUF versions not re-evaluated.
- [M] The opencode, hermes, omp and dsh cards say all trajectories are in the public bucket. Under inkling-2-mini I found only pi files in sbp-hard51 and tb21-full. The opencode +17.6 cannot be rechecked per task from there today.

## Cross-harness evidence

- Inkling: none found in the eight cards, the pi preview, or the passages I read of the write-ups. harness-adapters-for-all says each adapter is evaluated inside its own harness.
- Qwen3.8-27B, TB, one attempt [S, harness-adapters-at-scale]: pi adapter in OpenCode 44.8 -> 54.0 (OpenCode's own adapter 46.4 -> 52.4); pi adapter in Hermes 46.3 -> 56.1 (own 44.7 -> 58.8). About 45% fewer tool calls in both. No intervals given there.
- Same post, 300 AutomationBench tasks in a foreign agent loop: base 23.0, pi 27.0, opencode 25.3, merged 23.7, hermes 17.7. The authors call it noise, except perhaps hermes.
- Small independent Mac test (6 easy tasks, single runs) https://github.com/elsung/harness-adapter-efficiency : Qwen OpenCode adapter in a pi-style agent passed 5/6 where the pi adapter passed 6/6. Inkling + pi adapter at thinking off: 5,377 -> 4,229 output tokens, 6/6 both. That adapter was trained at effort high, so this is an off-setting test.
- Effort is also a mismatch axis: the Qwen4 post says gains at one reasoning level did not reliably transfer to others.
- Merged five-way Inkling adapter https://huggingface.co/pragmaticcs/Inkling-2-Mini-Pi-Hermes-OpenCode-Codex-OMP-Merged-SuperAdapter : a keyword search of the card found no benchmark result.

## What this means for the engine

- Cheapest useful test: base vs opencode adapter vs pi adapter, all inside OpenCode, same tasks, several attempts. I found no published pi-in-OpenCode result for Inkling.
- Measure output tokens and tool calls on shared solves first. That signal shows with 20 to 40 tasks; accuracy does not.
- Keep effort high and the four OpenCode tools off for a faithful check, then test the user's normal settings separately.
- The pi card reports about 20% lower speed when serving the LoRA at runtime in vLLM, and says a merged checkpoint avoids it.
