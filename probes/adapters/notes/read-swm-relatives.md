# Relatives of a symbolic world model outside the weights
Reader label: read-swm-relatives. Date 2026-12-23.
Labels: [S] source with URL, [E] estimate with arithmetic, [M] measured now. Nothing here was run on the engine. "Known" = given in the task.

## Short answer
- Best controlled test of memory against a LoRA: arXiv 2611.19700. Same 9B model, same task streams, same feedback, five orders. Context alone 28.8 to 49.4. GRPO LoRA alone 28.8 to 37.0. Both 51.6.
- So memory gives the larger part, a LoRA adds a small part on top. The two are not rivals. Those LoRAs were trained online on the same stream. They are not like the ready-made harness adapters.
- NeoCognition compares its symbolic world model (SWM) with SFT and RL and wins widely, but the test is its own and I found no code for the method.
- Closest to our setup: Skill-to-LoRA. It runs inside OpenCode, with a 27B model and rank-16 adapters. Gain is 6 tasks of 210. Weak evidence. No code released with v1.
- Self-written memory often fails. SkillsBench, AGENTS.md, CL-Bench (ACE) and the Salesforce re-test all show this.

## Which have open code AND a controlled comparison with fine-tuning
| Work | Open code (repo checked) | Compared with weight updates? | Note |
|---|---|---|---|
| Harrington 2607.07847 | yes, anneharrington/studying-cl, MIT | yes: GEPA, ACE vs SFT, SDFT, GRPO, SDPO | Qwen3-8B, not coding |
| GEPA 2507.19457 | yes, gepa-ai/gepa, MIT | yes: GRPO with LoRA, 24,000 rollouts | prompt programs, not long coding agents |
| WHALE 2609.00196 | yes, krafton-ai/WHALE, Apache-2.0 | yes: weights only, harness only, both | Qwen3.5-2B/4B |
| LatentSkill 2606.06087 | yes, yuaofan0-oss/LatentSkill, MIT | yes: full SFT, shared LoRA, per-skill LoRA, skill in prompt | Qwen3-8B |
| Test-time adaptation 2611.19700 | describes a framework on verl; I found no repo link in the PDF | yes, the cleanest | Qwen3.5-9B |
| ExpRAG 2603.18272 | found no repo link in the PDF | yes: LoRA, retrieval, both | small text worlds |
| Skill-to-LoRA 2606.16769 | "upon acceptance" | yes: skill text vs LoRA, inside OpenCode | 210 tasks; no error bars seen in the main table |
| NeoCognition SWM blog | none found | yes: SFT and RL | vendor test |
| ACE 2510.04618 | yes, ace-agent/ace, Apache-2.0 | none found in the paper | see CL-Bench below |
| AWM 2409.07429 | yes, zorazrw/agent-workflow-memory, Apache-2.0 | none found by text search | web tasks |
| ExpeL 2308.10144 | yes, LeapLabTHU/ExpeL, Apache-2.0 | argued in text; I did not find a table | |
| ReasoningBank 2509.25140 | yes, google-research/reasoning-bank, Apache-2.0 | not checked in full | |
| WebDreamer 2411.06559 | yes, OSU-NLP-Group/WebDreamer, no license reported by the GitHub API | tunes the world model, not the policy | |
| PoE-World 2505.10819 | yes, topwasu/poe-world, MIT | compared with PPO, not with an LLM LoRA | Atari |
| CL-Bench 2606.05661 | yes, pgasawa/continual-learning-bench, Apache-2.0 | no, context methods only | |

## Details

### 1. Context against weights, one protocol. https://arxiv.org/pdf/2611.19700
[S] Table 2, mean success over four worlds, 109 tasks, five seeds:
- frozen 28.8 +/- 0.4; SDPO LoRA 27.1; GRPO LoRA 37.0 +/- 0.7
- best context policy (Prefix, Successful only) 49.4 +/- 1.0; plus GRPO 51.6 +/- 1.3
- SWE-bench Verified, xarray only (22 tasks): frozen 13.4, GRPO 21.8, best context 39.4, best hybrid 39.9
- LoRA rank 32, alpha 32, all linear layers but the output head. GRPO sees 32 attempts and takes 8 optimizer steps per task.
- Retained context allowance 75,776 tokens. Raw past attempts, no summaries.
- Context makes the agent skip inspection and checking. GRPO brings part of that back.
- On the SQL world GRPO was slightly ahead of context (33.1 vs 32.7).
Limits: one model, small worlds, best policy picked after the fact, first-round score only. Feedback from the grader enters memory, so this is not unsupervised.

Cost for us: [E] 75,776 tokens / 636 tokens per second = 119 seconds for a cold read. The Prefix policy only appends, then stops. Its start stays the same, so a prompt cache can reuse it. FIFO drops the oldest part and breaks the cache. Prefix-Successful was also the best policy in the paper. Good fit.

### 2. Easy to hard transfer. https://arxiv.org/pdf/2603.18272
[S] Table 3, Qwen 2.5-7B-1M, trained on easy tasks only:
| Method | ALFWorld easy | hard | ScienceWorld easy | hard |
|---|---|---|---|---|
| retrieval, no training | 67.1 | 54.1 | 20.0 | 15.6 |
| LoRA | 98.6 | 23.0 | 43.5 | 14.1 |
| LoRA trained with retrieval | 97.3 | 91.8 | 50.6 | 29.7 |
Retrieval added only at test time to a plain LoRA was mixed: 68.9 on ALFWorld hard, 12.5 on ScienceWorld hard.
Limit: the memory holds scripted expert runs, matched to the hard tasks. That is strong help.

### 3. NeoCognition SWM. https://neocognition.io/blog/continual-learning-is-world-modeling
The page is built by script. I read the text and chart data from its public page files.
- [S] An SWM is files and code: a map of the software, business knowledge, and programs as skills. The page cites SkillWeaver (2504.07079) for programmatic skills.
- [S] Expert phase of ApprenticeBench, 100 bills: Qwen 3.8 27B 0% with memory notes, 80% with SWM. DeepSeek V4.1 Flash 39% to 86%. Opus 5.5 88% to 91%.
- [S] Fine-tuning Qwen 3.8 27B: SFT best 11% at about $97; RL best 10% at $3,802, and 8% at $6,820. SWM 80% at $312.
- [S] "one SWM is learned through the apprentice phase and used by all the models." The chart data has the same learning spend steps for Qwen and DeepSeek ($67.04 to $312.19). So the small model did not build its own SWM. The page does not say plainly which model built it. It charts learning cost only for Opus 5.5 with an SWM. That Opus built it is my inference.
- [S] The memory baseline changes with who wrote the notes. With Opus's notes, DeepSeek gets 66% and Haiku 61% at max effort, not 39% and 9%. The fairer SWM gain is then 20 points for DeepSeek (86-66) and 22 for Haiku (83-61) [E].
- [S] Off-benchmark: Qwen 3.8 27B on an offline subset of OSWorld 2.1 went 46.2 to 78.7, partial-credit score.
- Vendor made the method and the benchmark. Haiku and Qwen points are one try. No code, paper or SWM file found. An empty-looking GitHub org named Neocognition has only a .github repo; I cannot confirm it is theirs.

Inkling-2-Mini claim, second hand only: https://agihunt.info/en/p/1a29993c2940bf1c5aa7def3584 relays a post by ysu_nlp of 2026-12-22. OSWorld 2.1 20 to 75, AutomationBench 36 to 63, ServeLearnBench 13 to 77, thinking off still 72 to 76. I did not read the original post. It does not say who built the SWM. No coding benchmark.
tjonesy10/just-keep-swm-ing is an unrelated hobby demo that calls itself hypothetical. It is not NeoCognition's code.

### 4. Eight methods, changing world. https://arxiv.org/pdf/2607.07847
[S] GEPA and ACE fit a new stage fast, then lose it at the next stage. SDFT and SDPO keep more. Online RL adapts best to changed facts but suffers from noisy rewards. Qwen3-8B, about 500 examples per stage. Code is MIT.
Lesson: memory also forgets when one shared text is rewritten.

### 5. GEPA against a GRPO LoRA. https://arxiv.org/pdf/2507.19457
[S] Qwen3 8B, six tasks: baseline 45.23, GRPO 48.91 with 24,000 rollouts, GEPA 54.85 with 3,936 rollouts on average. GRPO won AIME (38 vs 32). GRPO used LoRA; a full fine-tune check on one task looked alike.

### 6. WHALE, change both. https://arxiv.org/pdf/2609.00196
[S] Table 2 averages, harness only / weights only / alternating: SearchQA 38.29 / 38.27 / 48.34. Math 0.42 / 15.42 / 24.79. Chess 19.82 / 22.17 / 29.83. A better harness depends on the weights. So a harness tuned for the base model may not be right after an adapter is loaded.

### 7. Skills into LoRA
- Skill-to-LoRA, https://arxiv.org/pdf/2606.16769 [S]: OpenCode, vLLM, Qwen3.6-27B, QLoRA rank 16, 21 skills, 210 tasks. No skill 59, skill text 54, skill LoRA 65. [E] 65-59 = 6 tasks; treating the arms as independent, SE = sqrt(.281*.719/210 + .310*.690/210) = 4.5 points against a 2.9 point gain. Within noise by that rough test. Against no skill, token cost per step fell 4.89%.
  One adapter for many skills lost to separate adapters on all six control skills. This matters for merged super-adapters.
- LatentSkill, https://arxiv.org/pdf/2606.06087 [S]: a trained network turns skill text into a rank-8 LoRA. ALFWorld seen/unseen: skill in prompt 52.9/56.0, per-skill LoRA 45.7/50.0, shared LoRA 45.0/47.8, LatentSkill 74.3/69.4. 63.9% fewer prefill tokens on average. Ordinary LoRAs lost to plain skill text here.
  The network is tied to its base model, so it would need new training for ours.

### 8. Playbooks and self-written memory
- ACE, https://arxiv.org/pdf/2510.04618 [S]: AppWorld average with DeepSeek-V3.1, 42.4 base (59.4-17.0 [E]) to 59.4 offline with labels.
- CL-Bench, https://arxiv.org/pdf/2606.05661 [S]: with GPT-5.4, plain history had 20.1 gain at $18.4; ACE 8.6 at $62.8. Errors are wide.
- SkillsBench, https://arxiv.org/pdf/2602.12670 [S]: human-curated skills +16.6 points on average, +11.6 for software work. Self-written skills -8.1, -11.3 and -11.5 on three strong agents.
- SWE-Skills-Bench, https://arxiv.org/pdf/2603.15401 [S]: 92 of 98 public software skills show no significant effect; 76.6 to 76.9 overall.
- AGENTS.md test, https://arxiv.org/pdf/2602.11988 [S]: machine-written files changed SWE-bench by -0.5% (p = 0.87) and raised cost by 20%. Human ones +2.4% (p = 0.21).
- Fragility, https://arxiv.org/pdf/2608.18066 [S]: ReasoningBank +1.5 points in the default task order, -4.5 in shuffled order. Run-to-run spread grew in 17 of 24 cases.
- Representation, https://arxiv.org/pdf/2604.27003 [S]: raw runs moved from easy to harder tasks cost 9.5 and 7.5 points; short insights gained 6.5 and 9.0.
  This conflicts in part with #1, where raw runs worked well. In #1 all tasks share one environment. Here the task type changes.

### 9. Planning in a world model
- WebDreamer, https://arxiv.org/pdf/2411.06559 [S]: VisualWebArena 17.6 reactive, 23.6 with GPT-4o as world model, 26.2 real tree search. Untrained Qwen2-VL-7B as world model 17.2, trained Dreamer-7B 21.9. So a weak untrained simulator gave nothing. Time per Reddit task 83.5 to 233.7 seconds.
- PoE-World, https://arxiv.org/pdf/2505.10819 [S]: Python rules learned from short demos. Montezuma score 100 against 0 for WorldCoder and for PPO at 20 million steps. But on Pong it had -12.33 and PPO at 20 million steps had +17.
- Warning, https://arxiv.org/pdf/2607.14169 [S]: a code model can score 1.000 on sampled transitions and still hold a wrong rule. A random check misses rare events that good play reaches.
- For coding, the shell, tests and git are already a real, resettable world. Simulating them seems a poor first use of a one-chat engine. This is my judgement, not a sourced result.

## What this suggests for the project
1. Test four arms on the same tasks: base; opencode adapter; base + repo memory; adapter + repo memory. The literature predicts memory gives more inside one repo, and the adapter adds some. That is a guess for Inkling. Nobody has published this grid for it, as far as I found.
2. Memory format: append-only prefix of successful past runs from the same repo, then a cap. It is the best policy in #1 and is cheap with prefix reuse.
3. Skills as checked programs, not more prose. Keep one only after a test passes. Drop it when it fails.
4. Shuffle task order, repeat at least three runs, and report spread. Published single-run gains are often smaller than the spread.
5. Keep the builder separate in the score. A map written by a frontier model is help from that model.
6. Do not assume a merged adapter keeps each part. In Skill-to-LoRA one pooled adapter lost to separate ones on all six control skills. In LatentSkill the gap was tiny (45.0 vs 45.7 seen). Neither test merged finished adapters, so this is only a hint.

## Gaps
- No open SWM code from NeoCognition found. Original Inkling SWM post not read.
- No paper found that puts Inkling-2-Mini memory and Inkling LoRAs in one table.
- No SWE-bench Pro test of memory against LoRA found.
- I read the key tables and sections, not every appendix. Repo code was not run; I checked only that repos exist and their license field.
