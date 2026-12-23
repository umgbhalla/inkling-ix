# NeoCognition Symbolic World Model (SWM): reading notes

Read on 2026-12-23. Labels: [S] source, [E] estimate with arithmetic, [M] measured by me. There are no [M] results here.
The company blog text and chart data were read from its JavaScript bundle. Posts were read through a public mirror of X (api.fxtwitter.com).

Sources
- B = https://neocognition.io/blog/continual-learning-is-world-modeling (dated December 2026, sitemap 2026-12-08). Text and data: https://neocognition.io/assets/ContinualLearning-WEGX9i2Z.js
- A = https://neocognition.io/blog/apprentice-bench (the benchmark)
- T0..T3 = Yu Su, 2026-12-21: https://x.com/ysu_nlp/status/2135058002109751521 , .../2135058003992940790 (table) , .../2135058008766107920 (thinking) , .../2135058011626561784 (public benchmarks)
- L = Yu Su launch thread, 2026-12-08: https://x.com/ysu_nlp/status/2130335021571702790

## 1. What it is (company description) [S: B]
- Structured files and code, outside the weights. The agent writes them while it does the job.
- Three parts:
  1. A map of the software: what each button does, how it responds, where it sits.
  2. Knowledge of the business: policies, vendors, people, how work is judged.
  3. Programmatic skills: executable programs in a domain-specific language, with process, exception handling, pre- and postconditions, and operations based on the map.
- It is not a neural world model and not a LoRA. The base weights do not change.
- The skills idea cites SkillWeaver (https://arxiv.org/abs/2504.07079 , Yu Su is an author). That abstract reports that skills made by strong agents raise weaker agents by up to 54.3% on WebArena.

## 2. How it is learned and used [S: B]
- Loop on every step: work, learn, consolidate into the SWM, use it in later steps.
- ApprenticeBench: learn on 100 bills with feedback, then test on 100 new bills with no feedback.
- ONE SWM is learned in the apprentice phase and used by ALL models in the expert phase. So small models received a ready SWM; they did not each build one.
- Which model built that shared SWM is not stated in the passages I read. The learning-cost chart (Figure 6) is for Opus 5.5 with an SWM, so Opus is my inference, not a fact.
- Learning spend: $312.19 at the end point.
- OSWorld 2.1: agents explore each task's own desktop environment first, without being told the task. No verifiable feedback.
- AutomationBench: learned online on 100 tasks, tested on 100 held-out tasks. ServeLearnBench: learned online from serving feedback.
- Replay example: task 1 took 74 own actions + 5 skill runs; task 2 took 3 + 14; task 5 took 0 + 17. Tasks 1 and 2 failed review, task 5 passed.

## 3. Inkling 2 Mini results (company numbers) [S: T1-T3 images]
ApprenticeBench expert phase, 100 tasks, time and cost are medians:

| Agent | Success | Minutes | Cost |
|---|---|---|---|
| Inkling 2 Mini, with Opus 5.5's memory notes | 18% | 74.6 | $1.73 |
| Skydive | 26% | 3.3 | $0.25 plan / $6.57 API |
| Opus 5.5, memory notes | 88% | 19.1 | $12.48 |
| Inkling + SWM, no thinking, OpenRouter | 72% | 2.6 | $0.02 |
| Inkling + SWM, max thinking, OpenRouter | 82% | 3.7 | $0.03 |
| Inkling + SWM, no thinking, on a MacBook | 76% | 3.0 | $0.0006 electricity |

- The 82% is a cloud result. The MacBook result is 76%, with thinking off.
- Without the SWM and without thinking, the chart puts Inkling near 1% (read from the plot).
- 72% and 76% are both no-thinking runs, on different hosts. [E] For 76 of 100, the 95% interval is about +/-8.4 points: 1.96*sqrt(0.76*0.24/100). So that gap is within noise.
- MacBook Pro chip, memory, engine, quantization and token speed: not found.

Public benchmarks, Inkling without and with SWM:
- OSWorld 2.1: 20% to 75%. 82 offline tasks, PARTIAL credit, not strict pass rate.
- AutomationBench: 36% to 63%. 100 test tasks.
- ServeLearnBench: 13% to 77%. 3,210 test tasks, mean score on hidden-rule tasks.
- The chart does not say that these three ran on a MacBook. An aggregator says so for OSWorld; I found no primary support.

## 4. Results for other models (company numbers) [S: B]
ApprenticeBench expert phase, memory notes to SWM, success and mean cost per task:
- Opus 5.5: 88% $12.29 to 91% $2.81 (mean of 4 tries)
- DeepSeek V4.1 Flash: 38.75% $0.66 to 86% $0.143 (mean of 4 tries)
- Haiku 5.5: 9% $3.13 to 83% $0.65 (one try)
- Qwen 3.8 27B: 0% $5.97 to 80% $0.91 (one try)
- [E] 12.29/0.143 = 86. The company rounds this to "about 1/90".

Fairer baseline, from Figure 5: give small models Opus's notes instead of their own.
- DeepSeek 66% (max), so SWM adds 20 points, not 47. Haiku 61%, so SWM adds 22 points, not 74. [E] 86-66, 83-61.
- Part of the headline gain therefore comes from whose experience is shared, not only from the SWM format.

Lower thinking: DeepSeek + SWM 83% at low, 82.25% at high, 86% at max.
All four tries pass: Opus 78% to 86%, DeepSeek 32% to 83%.
SFT and RL on the same job, Qwen: SFT at most 11%, RL at most 10% for up to $6,820. DeepSeek: SFT at most 19%, RL at most 23%. These are the company's own baselines for its competitors' method.
150-question exam: Opus 26 to 116 correct, DeepSeek 20 to 111.
OSWorld 2.1 offline, partial credit: DeepSeek 61 to 84.5, Qwen 46.2 to 78.7, Haiku 72.4 to 81.2, Opus 87.2 to 88. The Haiku and Opus baselines are Anthropic's published numbers, not reruns.

## 5. Independent evidence
- No independent replication of any SWM result found.
- ApprenticeBench was made by the same company. Its expert phase was added for this work. No human ran it; the 51% human mark is estimated from the apprentice phase.
- Meta's model card gives Inkling 2 Mini 10.0 on OSWorld v2.1 at xhigh effort: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF . NeoCognition's baseline is 20%. Metric, task set and agent setup may differ, so this is not a contradiction. It shows that the baseline moves with setup.
- The 82-task offline subset is real and separate from the full 108 tasks: https://benchlm.ai/benchmarks/osworld-2-1 . That page says Sonnet 5.5 scores 80.1% on all tasks and 83.9% offline, so the two must not be mixed.
- ServeLearnBench is by another group (https://arxiv.org/abs/2610.07792). It finds that continual adaptation is costly and can degrade behaviour that was already correct. That is a useful independent warning for SWM-like systems, but it did not test SWM.

## 6. Not released
- No paper on SWM found (arXiv author + phrase search returned 0). No code, SWM file, skill language or prompts found.
- The blog offers design partnerships only. A third-party review also found no download: https://teknikforce.com/blog/project-skydive-alternatives
- The public repo https://github.com/tjonesy10/just-keep-swm-ing calls itself hypothetical. It is not the company's code.

## 7. What this means for a local engine (my reading)
- SWM and LoRA are separate layers. One changes text and tools, the other changes weights. No source tests them together.
- An SWM does not need engine changes in principle: it is files, code and tool calls. But a map and knowledge base must be read, so prompt reading speed and prefix reuse matter. SWM size in tokens is not published.
- [E] At 72 tokens/s written, 3.0 minutes is at most 180*72 = 12,960 tokens, before any time for prompts, images or the software. This is a ceiling on our engine, not their measured token count.
- Cheapest honest test: same task set, three arms: no notes, plain notes, notes + executable skills. Then add the adapter as a second factor. Build the notes with one fixed model and test on held-out tasks.
