# What belongs in weights and what belongs in readable memory

Reader notes, 2026-12-23. Labels: [M] measured now, [S] source, [E] estimate with arithmetic.
For the papers under "Read closely" I read the main results in the paper text, not every appendix. For items 3, 12, 13 and 15 I read the abstract, introduction and selected passages. For "Abstract only" papers, only the abstract unless stated. Almost all are arXiv preprints. I did not re-run any of them.

## Short answer

There are tested answers, but none for a coding agent on a model of our size.
The best rule so far has two questions, both answerable before training:
1. Does the item come back across unrelated tasks? If yes, weights.
2. Is it only right in one particular state? If yes, readable memory, fetched by that state.

Four further rules have direct tests behind them:
- Facts that change stay readable. Stale weights are worse than no memory, and a fresh note does not fully repair them.
- "I have no record of that" needs readable memory. Weights make up an answer.
- If weights answer from memory, check the answer against the text store. Guessing the right store from the question alone barely works.
- A new note does not automatically stack with an adapter. Test adapter plus notes, not each alone.

For us: harness habits (tool-call shape, when to run tests) fit the adapter. Repository facts, current state and decisions fit readable notes or an executable model. This is an inference from other domains, not a result on Inkling.

## Read closely

### 1. Component routing, GUI agents. The most direct test. https://arxiv.org/abs/2610.01787
- Same experience items sent to context or to LoRA. 3 model families of 7-8B, 2 phone environments, 3 seeds. [S]
- Weights minus context, in points: element locators +4.9, lessons +1.5 (interval includes zero in half the cells), procedures -4.2, state facts -4.1. [S]
- Routed beats the better single destination by 3.5 points on average; on one of six backbone/environment pairs it only ties. [S]
- Procedures copied 8 times in training move toward weights by 3.5 points. Removing state matching costs notes 3.4 to 3.9 points. [S]
- Changed app version: stale weights alone -8.4 points, fresh notes alone +3.3, both together 2.7 to 12.7 below notes alone. [S]
- Training on another model family's traces: -7.5 points. Reading the same traces as notes: +3.6. [S]
- My caution: "24 of 24 cells" is four component types repeated over six settings, split by a three-parameter line. That is closer to four independent points than 24. Phone GUI work, not code. Code "will be released".

### 2. Weight memory against text memory, user facts. https://arxiv.org/abs/2611.05636
- Qwen3.5-9B, HaluMem, 1,438 questions, 8 users. [S]
- Correct: SFT LoRA 36.9%, retrieval 47.8%, full extracted text 51.9%, on-policy self-distilled LoRA 59.9%, LoRA answer then checked against text 66.1%. [S]
- So the training method decides much of the result. Older "LoRA cannot hold facts" findings mostly used SFT.
- The gap closes with size: at 27B, distilled LoRA 62.6 against full text 61.4. [S]
- By age 80 sessions weights fall 59.9 to 32.4; retrieval 47.8 to 40.1. Retrieval leads after about 20 sessions. [S]
- Unrecorded facts: distilled LoRA 81.7, retrieval 89.1, checked hybrid 99.4. Without unknown-answer training data this category goes 88% to 1%. [S]
- Choosing a store from the question: at most +0.9 points from a classifier. Checking the produced answer: +6.2. [S]
- Rank 16 to 128 is nearly flat. [S]
- The paper's own advice conflicts slightly: section 4.3 says recent sessions to weights and the tail to retrieval; the conclusion says recurring knowledge to weights and "the recent and the absent" to text.
- Cost: write cost is repaid after about 600 queries against full context, about 10^5 against retrieval. [S]

### 3. Substrate asymmetry. https://arxiv.org/abs/2606.11712
- 50 synthetic users. Per-user LoRA wins style (+0.473 against +0.060 nat/token). [S]
- LoRA abstains on absent facts 8.7% of the time, retrieval 99.0%. LoRA recalls present facts 56.3% against 35.3%. [S]
- On Llama-3.1-8B-Instruct the style gain collapses to +0.003. So the style win is not general. [S]

### 4. Pre-registered robot-arm study. https://arxiv.org/abs/2610.30478
- Gemma-4-31B, rank-16 LoRA, 100 episodes per arm. [S]
- Memory distilled into weights: +1 point, not significant. The authors call the test underpowered and withdraw the claim rather than refute it. [S]
- Same weights plus retrieval: +34 points (exploratory); the registered contrast +23. [S]
- Base model plus the buffer 48, adapter plus the buffer 49. The interval still allows up to 14.6 points for the adapter. [S]
- On a harder task, retrieval +6 points, not significant. [S]
- Authors' reading: weights take the average correction, context carries the correction for this situation.

### 5. World models: fine-tuning, retrieval, both. https://arxiv.org/abs/2610.02542
- 5 text environments, 20 model/environment settings. Fine-tuning beats retrieval in 15 of 20. [S]
- Training the model to read retrieved past transitions wins 17 of 20: 77% of oracle reward against 60% for the next best. [S]
- Retrieval needs less data. A plain prompt beats fine-tuning or retrieval in 9 of 20. [S]
- Point for us: the winning hybrid was trained WITH notes in the prompt. Bolting notes onto a finished adapter is a different, weaker experiment.

### 6. Executable rules plus a fine-tuned model. https://arxiv.org/abs/2602.10480
- Mean accuracy over 3 environments: full SFT 64.1 / 68.6 (Llama 1B / Qwen 4B), hybrid 82.7 / 83.7. [S]
- Used 35 to 60% of the training pairs. [S]
- Rules act as scores on candidates. Feeding rules back as text gave 49.0 / 56.5 in their version. [S]
- Next-state choice is multiple choice. One open test: WebShop reward 0.2755 to 0.3276 over 100 sessions. [S]
- This is the closest hit for "adapter plus symbolic world model". It tunes the world model, not the acting agent.

### 7. Skill text turned into LoRA, inside opencode. https://arxiv.org/abs/2606.16769
- Qwen3.6-27B through OpenCode, 21 chosen skills, 210 tasks. One LoRA per skill, rank 16, q and v only, 24 MB. [S]
- Solved: no skill 59, full skill text 54, skill LoRA 65. Token cost against no skill: +13.4% and -4.9%. [S]
- My check: 65 against 59 of 210 gives z about 0.64, unpaired [E: difference 0.0286 / standard error 0.0445]. 65 against 54 gives about 1.18. Neither is clear evidence.
- A pooled LoRA did worse than the separate ones on six control skills. [S] That is a warning for merged adapters, on a small sample.
- Authors: skills that depend on concrete code examples may still need the text.

### 8. LatentSkill: text to LoRA for agent skills. https://arxiv.org/abs/2606.06087
- Qwen3-8B, ALFWorld: 74.3 seen and 69.4 unseen, 21.4 and 13.4 points above skill in the prompt; 64% fewer prefill tokens. [S]
- Per-skill LoRAs trained the ordinary way did worse than generated ones by 28.6 and 19.4 points. [S]
- Unrelated updates equal in size to the target: success falls to 2.99%, from 58.21% at a ratio of 0.75. [S] Update size matters when adding adapters.

### 9. Code2LoRA: one adapter per repository. https://arxiv.org/abs/2606.06492
- 604 Python repositories, Qwen2.5-Coder-1.5B, task: complete a test assertion. [S]
- Unseen repositories, exact match: generated LoRA 63.8, shared LoRA 47.4, retrieval 47.6. [S]
- Needs-the-repository subset: 38.1% against about 10% for retrieval. [S]
- On repositories made after the cutoff, one shared LoRA scores 72.3 against 72.2 (snapshot) and 74.1 (updated per commit). Most of the repository-specific gain is gone there. [S]
- Not agentic. Median target is about 3 tokens. No agentic search baseline. The generator has 340M to 713M parameters.

### 10. Doc-to-LoRA. https://arxiv.org/abs/2602.15902
- One forward pass makes the adapter in under a second. SQuAD: 82.5% of the score with the text in context. [S]
- Long documents: 0.857 (2Wiki), 0.48 (MultiFieldQA), 0.53 (QASPER) of the truncated-text score. [S]
- With an unrelated document loaded, SQuAD falls 0.201 to 0.096 (assistant prompt) and 0.175 to 0.126 (book text). [S] A loaded document adapter can hurt unrelated questions.

### 11. LoRA as knowledge memory. https://arxiv.org/abs/2603.01097
- Merging even the correct document LoRAs: best at one, then falls steadily up to five. [S]
- QuALITY on Qwen3-8B: text in context 72.89, LoRA alone 44.10, LoRA plus text 67.49. [S] Adding the adapter made reading worse here. On NarrativeQA the same combination gained 0.2 to 1.6 points on three of four models and lost 2.9 on the fourth, so the sign varies.
- Oddity: the "Single LoRA + RAG" QuALITY row repeats the "Single LoRA" row exactly in all four models. Possible table error. I do not use that row.

### 12. Context comes back after distillation. https://arxiv.org/abs/2606.11627
- Models distilled from a context often get worse when that context is shown again. [S]
- A no-context anchor term cut harm in 12 of 14 settings, by 7.2 points on average. Single seed. [S]

### 13. What RL leaves in a LoRA. https://arxiv.org/abs/2607.21351
- Attention-only LoRA stores 2.03 bits per parameter, MLP 3.06, on a tiny 2.2M-parameter base. [S]
- Planted two-digit secrets: SFT stores 92% of the bits, GRPO none. [S]
- Each of the six local adapters has 192 tensors and 13,369,344 parameters in F32 [M].
- Rough ceiling: 13,369,344 x 2.03 / 8 = about 3.4 MB [E]. This carries a tiny-model figure over to a much larger one, so treat it as order of magnitude only.
- They are RL-trained on attention, so I expect habits and few exact facts. Inference, not tested on these files.

### 14. Goals in weights, facts in retrieval. https://arxiv.org/abs/2606.26806
- TinyLlama: retrieval 0.973 on short facts, LoRA 0.483; goals 0.396 against 0.833. [S]
- Weak evidence: synthetic, tiny models, paraphrases not robust. At 7B the selection result reversed at default write strength. Deleting stale memory did not work (95 against 91 of 222, p = 0.57).

### 15. Do repository notes help coding agents? https://arxiv.org/abs/2602.11988
- Context files raise cost by over 20%. Developer-written ones: +2.4% on average, p = 21%. [S]
- Instructions in them are followed; overviews do not help. So "readable" is not automatically useful. Store non-obvious rules, not summaries.

## Abstract only
- Memory substrates, 11 methods in one harness: no single winner; choosing per regime beats the best fixed one. https://arxiv.org/abs/2608.15008
- UniMem: rare tasks in a text buffer, recurring ones in parameters (KV prefixes, not LoRA); I also read its ablation: removing retrieval costs under 1 point (47.22 to 46.45). https://arxiv.org/abs/2607.26017
- EDGE: retrieved experience used only as a training scaffold. https://arxiv.org/abs/2608.21946
- PatchWorld: world model as inspectable Python, no gradients. https://arxiv.org/abs/2605.30880
- Internalizer: document to LoRA for a 284B model; earlier work stopped at 14B. https://arxiv.org/abs/2610.11715
- LoRA generators compared: limited on unseen tasks. https://arxiv.org/abs/2612.32552
- Latent Merger: merge generated LoRAs before decoding, better than merging weights. https://arxiv.org/abs/2611.33048
- Doc-to-Atom: many small routed LoRAs per document. https://arxiv.org/abs/2606.12400
- Fading parametric memory: 86% of oracle on recall plus abstention. https://arxiv.org/abs/2611.25235
- On-policy context distillation. https://arxiv.org/abs/2602.12275 Text-to-LoRA. https://arxiv.org/abs/2506.06105
- Neurosymbolic LoRA claims the opposite split, facts to weights and style to prompts. Its tables test GSM8K, CliniFact and bAbi accuracy, not that split. https://arxiv.org/abs/2601.12711

## Where sources disagree
- Procedures: component routing puts them in context; the two skill-to-LoRA papers put them in weights. Likely reconciliation: the first counts short action runs that almost never recur (0.05), the others train repeatedly on one stable workflow. The 8x copy test fits this. Nobody has tested it directly.
- Facts: SFT loses to text, on-policy distillation can win on recent facts. Neither knows what is missing without help.
- Lessons: weights by a thin margin in GUI work; context only in the robot study.

## Practical split for this project (proposal, untested)
| Item | Place | Why |
|---|---|---|
| Tool-call format, edit habits, when to verify | adapter | recurs in every task |
| Repository paths, commands, API facts | notes | change with commits |
| Current plan, open failures | notes | state-bound |
| Hard rules that can be computed | code that checks | rule scores beat rule text in one study |
| "Not known" | notes plus a check | weights invent |

Text cost on this Mac: a 2,000-token note takes about 3.1 s to read the first time [E: 2,000 / 636 tokens/s, given rate]. Reusing a cached prefix would avoid repeats; I did not check whether the engine does so.

## Smallest useful test
Four arms on the same opencode tasks: base, adapter, base plus notes, adapter plus notes. Same seeds, several attempts per task.
The number to read is the interaction: (adapter+notes - notes) - (adapter - base). Negative means the two get in each other's way.
Add a stale-notes arm and a question whose answer is not in the notes.

## Not found
- No test of weights against notes for an agentic coding task per repository.
- No such test on Inkling, on a looped-layer model, or with quantized weights.
- No published hypernetwork (document or text to LoRA) for Inkling in my searches. I did not search the model hub exhaustively.
- No paper from NeoCognition that tests this split. My searches returned news and event pages only; I did not read them.
