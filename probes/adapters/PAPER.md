# Harness Adapters on a Looped, Quantized Model: What Exists, What Combines, and What One Mac Could Run

## Abstract

Small LoRA adapters now exist that tune Inkling-2-Mini for one coding agent at a time, such as OpenCode or pi. We ask three questions. Do they help? Can they be combined? How should an engine on one 64 GB Mac run them, given that the model runs its middle 12 layers three times and stores its experts in 4-bit and 8-bit formats?

We read the public evidence and measured six published adapters on the CPU. We found five things.

1. The best repeated gain is **less work per solved task**. Gains in solved tasks are less certain, and most single results are within noise.
2. The six adapters use almost the same input matrices (A) but learn mostly different changes. Because the input matrices match, one adapter of the usual size (rank 32) can hold their plain sum almost exactly. This is a fact about storage, not about quality.
3. The adapters change only attention matrices, and those are stored in BF16, not in 4-bit. Adding an adapter to them once is possible, but rounding weakens it to 71-84% strength (medians). Scaling the change by 1.25 first brings the medians to 0.99-1.12. This is measured on weights, not on answers.
4. A symbolic world model is a different layer: files and code outside the weights. It may complement an adapter. We found no test of the two together.

5. In a first small test in OpenCode, the plain model at thinking effort 0.2 wrote 80% fewer tokens than at 0.9, and the OpenCode adapter at 0.9 wrote 44% fewer. **Lower effort saved more than the adapter.** This is from six small tasks (Section 7.1).

**Labels.** [M] measured in this project. [S] stated by a source, see the reference number. [E] our estimate, with the arithmetic. "Company claim" marks results that a vendor reports about its own product. Adapter card scores are also reported by the adapter makers themselves.

## 1. What adapters are

A LoRA adapter leaves the base matrix W alone and adds a small change made of two thin matrices [1]:

    y = W x + s B (A x)

Here A reads the input in a few directions (the rank, 32 here), B writes the output, and s is the strength (alpha / rank = 64 / 32 = 2 here).

A **harness** is the program around the model: OpenCode, pi, Codex and so on. It defines the system prompt, the tools and the loop. A **harness adapter** is a LoRA trained by reinforcement learning inside one unmodified harness. The published recipe rewards a solved task and also pays a little for fewer tool calls and fewer tokens [2, 3].

There are three ways to use an adapter:

| Way | What happens | Main trade |
|---|---|---|
| Live | The engine computes the extra term for each token | Small extra time, easy to switch |
| Folded | The change is added to W once | No extra time, but rounding changes it |
| Merged, then live or folded | Several adapters are joined first | One file for several harnesses, possible interference |

## 2. What exists

### 2.1 Adapters for Inkling-2-Mini

| Adapter | What it changes | Best supported result [S] | Caution |
|---|---|---|---|
| harness-hub pi [4] | attention | Terminal-Bench 2.1 at 1 hour, average of three attempts: 44.2 to 56.9% | At 4 hours the gain is noise |
| harness-hub opencode [3] | attention | SWE-bench Pro hard-51: 47.1 to 64.7%, +17.6 ± 13.1 points | One attempt per task; Terminal-Bench +1.2 ± 7.2 is noise |
| harness-hub codex [5] | attention | SWE-bench Pro, average of three attempts: 46.7 to 60.7%, +14.0 ± 9.9 | Best-of-three gain is noise |
| harness-hub hermes [6] | attention | SWE-bench Pro, best of three: 72.0 to 84.0% | Exact sign test gives p = 0.070 [M] |
| harness-hub omp, dsh [7, 8] | attention | Fewer tokens on SWE-bench Pro | No significant gain in solved tasks |
| spheron opencode [9] | attention | Accuracy changes are noise | Headline token cut comes from the effort setting |
| nakranivaibhav opencode [10] | attention, experts, output head | SWE-bench Pro hard-51: 37.25 to 48.04%, two seeds | 1.5 GB; needs expert support |
| pragmaticcs merge of five [11] | attention | None published | Quality unknown |
| Weight-Space Programming [12] | output matrix plus one tensor per adapter | 136 of 155 against 133 | Three tasks is within noise; built without training |
| Swift, short thinking [13] | attention | 25.2% fewer thinking tokens on Terminal-Bench, same score | Tested at maximum effort, not in OpenCode |

We recomputed the pi one-hour result from the public task files. Counting a task as solved if any of three attempts solved it, 14 tasks were won and 1 lost. Timeouts fell from 124 to 67 of 267 attempts [M]. This suggests that the adapter helps the model finish in time more than it adds skill.

The opencode result has 11 tasks won and 2 lost, p = 0.0225 in an exact sign test [M]. Corrected for looking at six adapters, that is about 0.135 [E: 0.0225 x 6]. **The gain is suggestive, not settled.** The card says that its run files are public, but we found none for this adapter in the public bucket. So we could not recompute it task by task.

### 2.2 The steadier gain is less work

On tasks that both models solve, the opencode adapter writes 30% fewer output tokens on Terminal-Bench 2.1 (42 tasks) and 14% fewer on SWE-bench Pro (22 tasks) [S 3]. On the first set, the means are 19.1k and 13.3k tokens. At 72 tokens/s that is about 81 seconds less writing per task [E: 5,800 / 72]. The same pattern appears on Qwen4-35B-A3B: 24 to 45% fewer tokens, with solved tasks about level [S 14].

There is a cheap rival. In Spheron's published results on Terminal-Bench, the plain base model goes from a median of 23,483 tokens at high thinking effort to 4,486 with effort off, and solves 34 instead of 38 of 89 tasks [M, from the files in 9]. **Any fair test needs the base model at lower effort as its own arm.**

### 2.3 Does an adapter work in another harness?

On Qwen3.8-27B, the pi adapter inside OpenCode went from 44.8 to 54.0%. OpenCode's own adapter went from 46.4 to 52.4%. These are single attempts with thinking off [S 15]. We found no such test for Inkling. An independent study with a smaller model found only small gains and no significant transfer to an unseen harness [S 16].

## 3. Our measurements

All measurements in this section ran on the CPU. We compared the six harness-hub adapters with the official BF16 attention matrices. A second pass with separately written code checked the main numbers. This includes the fold at 1.0 and 1.25 in Section 3.2, which now covers all 96 matrices of all six adapters.

### 3.1 The adapters share a start, not a skill

| Quantity [M] | Value |
|---|---|
| Tensors and values per adapter | 192 tensors, 13,369,344 values |
| Size of the change against the weights | 0.15 to 0.21% |
| Likeness (cosine) of the A matrices between adapters | 0.9992 to 0.9995 |
| Likeness of the full changes | 0.024 to 0.056, mean 0.035 |
| Mean likeness, layers 0-10 and layers 11-23 | about 0 and 0.060 |
| Highest likeness in a single matrix | 0.27 (pi and hermes, layer 18) |

The near-equal A matrices look like one shared random start. Their values still fit a fresh uniform start, and the public training script fixes the seed at 0 [S 17]. The released runs used a different launcher from that script, and we did not recreate the start, so this is a strong inference, not a proof.

If we model the likeness as one direction common to all six, that direction holds about 4% of the energy (squared size) of a change on average, from 2.0% for opencode to 6.2% for pi [M]. We cannot say that the rest belongs to the harness. There is one training run per harness, so harness effect and run-to-run noise are mixed.

Low likeness also does not mean "no interference". All six adapters read almost the same 32 input directions in each matrix, so their changes act together on almost every input.

### 3.2 Folding an adapter into the weights

The changes are so small that many are less than half a BF16 step. They round back to the old value.

| Fold into BF16 attention [M] | Strength kept | Error, whole matrix | Error on inputs the adapter reads |
|---|---:|---:|---:|
| opencode, scale 1.0 | 0.80 | 0.62 | 0.22 |
| opencode, scale 1.25 | 1.09 | 0.68 | 0.14 |
| pi, scale 1.0 | 0.71 | 0.69 | 0.31 |
| pi, scale 1.25 | 0.99 | 0.74 | 0.13 |
| mean of all six, scale 1.0 | 0.43 | 0.84 | not measured |

Errors are relative to the size of the wanted change. The strength figures already contain the shrink, so the columns must not be added. Values are medians over 96 matrices. The last column uses synthetic inputs.

At scale 1.0, a fold acts roughly like a weaker adapter plus some noise. At 1.25 the shrink is about repaired: the other four adapters keep 1.00 to 1.12 [M]. Codex, the largest, overshoots the most, so the best scale differs a little per adapter. The whole-matrix error rises, but the error on the inputs the adapter reads falls. Whether answers improve is unknown.

The result for real expert changes is very different. We took one public adapter that also trains the experts [10] and re-encoded a sample: 8 of 128 experts in 7 of 24 layers. In the 4-bit layers **no value moved at all**. In the 8-bit layers 1 to 5% of the change survived [M]. A published study also reports that a simple merge into 4-bit weights can remove most of an adapter's gain [S 18]. The six harness-hub adapters avoid this problem, because they do not touch the experts.

Live use is not free of rounding either. The engine also rounds each output to BF16. On inputs from one short chat, that rounding was 0.79 times the size of the opencode change (median). The error of the fold itself, before output rounding, was 0.47 [M]. A folded matrix has the output rounding too. So "live is exact" is true for the weights, not for the computed output.

We also compared next-token predictions on one 166-token chat. The test could not separate no adapter, a live adapter and a folded one. Computing the same live adapter in another rounding order moved the predictions as much as removing the adapter did: a mean KL distance of 0.055 in both cases [M]. A useful test needs many texts.

### 3.3 What OpenCode sends

We recorded OpenCode 2.6.7 against a stub server, with no model behind it.

| Request | Tokens [M] | Reading time at 636 tokens/s [E] |
|---|---:|---:|
| First request, 2.6.7, default tools | 7,187 | 11.3 s |
| First request, 2.2.7, the adapter card's settings | 5,325 | 8.4 s |
| Title request, sent at the same time | 505 | 0.8 s |

The rate of 636 tokens/s comes from a 1,208-token prompt on the Base model [M]. We have not measured it at these lengths or on the Instruct model, so the times may be longer.

In a ten-request run with two subagents, reading everything again each time costs 57,944 tokens. Keeping one prefix per chat costs 12,704 [M]. Keeping the prefix is necessary, not a detail.

## 4. Combining adapters

### 4.1 What we measured

A plain sum keeps every parent at full strength but adds the changes of the others. In the six-way sum, each parent is kept at 1.13 to 1.27 of its strength, and the foreign change is 2.0 to 2.9 times its own size. For opencode plus pi, the foreign part is 0.79 times the size of opencode and 1.27 times the size of pi [M]. Foreign change may be harmful, harmless or useful.

Because the A matrices are almost equal, cutting the six-way sum back to rank 32 loses 0.13% of its energy, which is 3.6% of its size [M]. A live merged adapter can therefore be as small as a single one. For a folded adapter the rank does not matter.

This shortcut has a trap. The "linear" merge option of the PEFT library adds the A matrices and the B matrices separately [S 19]. With N adapters that share A, the result is about N times too strong [E]. Safe choices are exact joining, a rank cut by SVD, or summing B on the average A.

### 4.2 What the published merge shows

The harness-hub Qwen3.8-27B super-adapter joins pi, hermes and opencode at weight 1/2 each [20]. We compared 90 of its 256 modules with the parents: its A matrices match bit for bit, and its B matrices equal half of the parents' B bit for bit [M]. We then compared the public per-task grades, with one attempt per task:

| Comparison, mean of six harness and benchmark pairs | Difference in points [M] | 95% interval |
|---|---:|---|
| 1/2 merge against base, thinking off | +9.4 | 3.9 to 14.8 |
| 1/2 merge against the matching specialists, thinking off | -5.3 | -10.3 to -0.2 |
| 1/2 merge against the matching specialists, thinking on | +5.1 | 0.5 to 9.7 |
| 1/3 merge against 1/2 merge, thinking off | +3.7 | -1.3 to 8.6 |

These are several comparisons without correction, and two are only just significant. The specialists were trained with thinking off, so the third row may not carry over to Inkling. The weight 1/2 was chosen with earlier checkpoints on one of the two benchmarks. It is not shown to be best.

The merge for Inkling from pragmaticcs combines five parents with a more complex method [11]. Its card gives no scores. By weights it behaves much like a plain sum at about 0.38 per parent [M]. Plain sums at 1/3 and 1/2 are therefore the right cheap controls.

### 4.3 What the wider literature says

- In a close match (rank-32 LoRA experts trained by reinforcement learning), an exact weighted sum scored 62.3 and 52.0 on two model sizes. Adding the thin factors A and B separately scored 62.7 and 52.8, and TIES (a voting method) on those factors scored 59.0 and 45.0 [S 21]. The own-domain adapters scored 63.7 and 53.5. More complex was not better there.
- Merging can fail completely. In one agent study, tool use on a Llama 8B model fell from 51% to 0% for all twelve standard merges in the main table. On a Qwen 7B model it fell from 30% to between 0 and 2% [S 22]. **Valid tool calls should be the first check of any merge.**
- Changing adapters inside a chat makes the stored chat state wrong. Reusing it cost 3.35 to 5.68 points in one study, across four averages (two models, two benchmarks) [S 23]. The exact fix is to read the chat again.

**Our reading:** for one known harness, start with its own adapter. A merge has to earn its place, either by serving several harnesses at once or by beating the specialist.

## 5. Symbolic world models and how they fit

### 5.1 What NeoCognition claims

NeoCognition describes a symbolic world model (SWM) as structured files and code outside the weights. It has a map of the software, knowledge of the business, and skills written as small programs with checks before and after [S 24]. It is not a LoRA, and it is not a neural world model.

| Test, Inkling-2-Mini (company claims) [S 25, 26] | Without SWM | With SWM |
|---|---:|---:|
| ApprenticeBench, cloud, maximum thinking | 18% | 82% |
| ApprenticeBench, thinking off | about 1% (read from a chart) | 72% in the cloud, 76% on a MacBook |
| OSWorld 2.1, 82 offline tasks, partial credit | 20% | 75% |
| AutomationBench, 100 tasks | 36% | 63% |
| ServeLearnBench, mean score on hidden-rule tasks | 13% | 77% |

The ApprenticeBench baselines used memory notes written by a stronger model. The source does not say that the 1% baseline ran on a MacBook. Four limits matter:

- ApprenticeBench is the company's own benchmark.
- On that benchmark one ready SWM was learned once and shared by all models. Inkling was not shown to build its own.
- We found no paper, code, example SWM or independent repeat.
- None of these is a coding test in a repository.

The company also reports that fine-tuning did poorly on the same job (Qwen 3.8 27B: at most 11%, against 80% with the SWM) [S 24]. It built both the method and the baselines, so this says little about harness adapters.

### 5.2 What independent work suggests

| Question | Evidence [S] |
|---|---|
| Memory or LoRA? | On 109 tasks with a 9B model: frozen 28.8%, online LoRA 37.0%, best memory policy 49.4%, both 51.6%. On its 22 coding tasks the LoRA added only 0.5 points to the best memory [27] |
| What belongs where? | In phone-screen agents, items that recur did better in weights, and facts tied to one state did better in text [28] |
| Rules as code? | Executable rules plus a fine-tuned small world model predicted next states better than fine-tuning alone: 82.7 against 64.1%, and 83.7 against 68.6% [29] |
| Do repository notes help? | Developer-written files gave +2.4% on average, not significant (p = 0.21), at higher cost [30] |
| Do memory systems help coding agents? | Verified past experience helped four of five solvers by 1.1 to 4.5 points, but 11 of 12 pairings with an existing memory system did not beat no memory [31] |

### 5.3 A proposed split

This split is our proposal. It is not tested on Inkling.

| Knowledge | Place | Reason |
|---|---|---|
| Tool-call habits, when to test, when to stop | Adapter | The same in every task |
| Repository facts, commands, current plan | Checked notes | They change with commits |
| Rules that a program can check | Code | Checking is safer than remembering |
| "Not recorded" | Notes plus a check | Weights tend to invent an answer |

The two layers can also work against each other. The number to read is the interaction: the gain of the adapter with notes minus its gain without notes.

## 6. Design for one Mac

### 6.1 First step: fold

The engine writes about 72 tokens/s on the Base and the Instruct model, and reads about 636 tokens/s on Base [M]. It reads the attention matrices in BF16, with an optional 12-bit packed table built from them.

The first design adds 1.25 times one adapter to the 96 attention matrices, in a separate copy, and rebuilds the table. The packed size stays almost the same: 725.1 against 725.3 MB, checked at scale 1.0 [M]. No kernel change is expected and no extra work per token. Loading such a file has not been tested. Changes must be summed before rounding, and rounded once.

FP16 attention would keep the change almost exactly (error 0.11) [M]. But the current kernels read BF16, and losing the packed table would add about 5% reading time per token [E: 362 MB / 510 GB/s = 0.71 ms of 13.9 ms].

### 6.2 Second step: live, if needed

    y = round( W x + s[adapter, layer run] x B (A x) )

The sum stays in 32 bits and is rounded once. At strength 0 the engine must follow today's path, command for command.

| Cost of one live adapter per token | Value [E] |
|---|---|
| Extra multiplications | 26.7 million: 557,056 per layer run x 48 |
| Extra reading | 53.5 MB: 26.7 million x 2 bytes |
| Arithmetic share | about 0.1 ms: 53.5 MB / 510 GB/s |
| Total step | 14.5 ms, from 13.8 ms, with 96 added stages at 6.3 µs |
| Writing speed | about 69 tokens/s, plausible range 67 to 72 |

The number of small GPU stages matters more than the arithmetic. Other runtimes report larger losses on server GPUs: 6 to 7% in one SGLang test and 9 to 10% in another, both with 32 requests at once [S 32; the second is E: 3,550-3,590 against 3,950 tokens/s], and about 20% in vLLM [S 4].

### 6.3 The loop

The middle 12 layers run three times with the same weights. A folded adapter must therefore have the same strength in all three passes. Live use allows a separate strength per pass, with one number per layer run.

Per-pass strength is not a new idea. It has been published for a vision model and an audio model [33, 34]. The evidence is mixed:

- On Inkling itself, pushing the same direction at layer 17 changed the answer language in 0, 25 and 99% of prompts for passes 1, 2 and 3 (company blog) [S 35]. So the passes are not equal. This was not a LoRA.
- On the looped model Ouro, a normal LoRA that was active only in the last loop scored 6.07% on GSM8K, against 85.34% with all loops on [S 36].
- With three loops, separate LoRAs per loop stayed within two points of one shared LoRA [S 37].

We found no published test of per-pass strength on an already trained Inkling adapter. Not finding one is not proof that none exists.

### 6.4 Serving OpenCode

- Provide a streamed chat interface with tool calls.
- Keep one prefix per chat and queue overlapping requests. A title request starts together with the first main request [M].
- Reuse the token ids that the model wrote. The official template sorts tool arguments by name, so rendering them again can break the kept prefix.
- Never let text from a file become control tokens.
- Set temperature 1.0 and effort 0.9 in the server. OpenCode did not send them in our recordings [M].
- Store the adapter hash and strength with every cached chat. A public llama.cpp bug came from reusing a cache after such a change [S 38].
- Tell OpenCode the context limit. Without it, automatic compaction does not start by itself. With 131,072 tokens it starts at 111,412 [E: 131,072 minus 15%; rule from 39].
- Test first with OpenCode 2.2.7 and the card's tool settings, because the adapter was evaluated there [S 3].

## 7. Proposed experiments

Only a small version of step 4 has been run, see Section 7.1. All times are estimates. The GPU runs are longer than the project's 2-second limit for GPU bursts, so they need the owner's approval first.

| Step | Test | Stop or change if |
|---|---|---|
| 1. Fold and score | Five builds: base; pi at 1.0; pi at 1.25; opencode at 1.25; half pi plus half opencode. Score public pi-written texts and base-written texts | Strength 0 changes any byte, or the pi effect on 80 texts includes zero. Then use a live LoRA in another runtime as a control. Drop the merge if it keeps less than half of pi's gain |
| 2. Server | 27 saved requests and 20 small sessions; kept prefix against a full reread | Greedy tokens differ |
| 3. Long chats | Read 5,000, 32,000 and 98,000 tokens, then write 256, three times | Under 36 tokens/s at 98,000: lower the context limit |
| 4. Real tasks | 40 local repository fixes with hidden tests. Arms: base at effort 0.9, base at effort 0.2, opencode fold at effort 0.9 | Low effort matches the adapter, or the adapter loses more than 3 tasks net |
| 5. Merge | Only if step 1 passes and one model must serve several harnesses. Include 1/3 and 1/2 and both single adapters | Tool calls break, or the specialist is clearly better |
| 6. Adapter and notes | Base; adapter; checked notes; both. Add a stale-notes arm | The adapter adds nothing once notes are present |
| 7. Per-pass strength | Live only. Start with mild settings such as 0.5, 1, 1. Score real tool calls | Step time over 15.0 ms, or generation breaks |

Step 1 is meant to show that the pi fold raises the probability of pi-written text and lowers it for base-written text. It cannot show the same for opencode, because we found no public Inkling runs for that adapter. Five builds with 20 texts of 8,000 tokens take about 21 minutes [E: 160,000 / 636 x 5].

Step 4 needs 120 runs, or about 4.8 hours of model time [E: (8,000 / 72 + 20,000 / 636) x 120]. Reading time for long chats, tools and task selection come on top. If base solves 80% of the tasks, about 26 pairs are solved by both arms [E: 40 x 0.8 x 0.8]. That can show token cuts of roughly 26 to 34% [E: assumed spread of 0.56 to 0.76 in log tokens per pair, 80% power]. It cannot reliably show a cut of 14%.

Report three things together: tokens on shared solves, number of solves, and minutes per solve including failures.

### 7.1 First runs in OpenCode

We folded two builds, opencode at 1.25 and pi plus opencode at 0.625 each, and ran them in the engine. Six small tasks with hidden checks, at most three runs each, 900 seconds per run. Five tasks, per complete round [M]:

| Version | Complete rounds | Checks passed | Minutes per round | Tokens per round | Of these, thinking |
|---|---:|---:|---:|---:|---:|
| plain, effort 0.9 | 3 | 209 of 210 | 43.4 | 90,673 | 67,392 |
| OpenCode adapter, 0.9 | 3 | 210 of 210 | 23.6 | 51,099 | 32,795 |
| pi + OpenCode combined, 0.9 | 1 | 70 of 70 | 20.6 | 45,083 | 30,180 |
| plain, effort 0.2 | 2 | 139 of 140 | 9.0 | 17,935 | 7,107 |

The sixth task was solved in 2 of 2 runs by plain at 0.2, 1 of 3 by the adapter, 0 of 3 by plain at 0.9 and 0 of 1 by the combination. No version wrote a broken tool call.

By the rule of step 4, low effort matches the adapter, so the adapter is not needed on tasks like these. The adapter at effort 0.2 was not run. The runs were stopped after 60 of 72. The GPU clock varied between runs, so tokens are a better comparison than minutes. All runs: [results](README.md).

## 8. Limits

- **Closeness in weights is not quality in use.** Keeping 80% of a change does not mean keeping 80% of a benchmark gain.
- Adapters ran in the engine only folded into the weights. All speeds with a live adapter are estimates.
- Our own task results come from six small tasks and at most three runs each. They do not show what happens in large projects.
- Most scores come from the makers of the adapters. Many use one attempt per task. In one public set, two runs of the same base model differed on 13 to 15 of 89 tasks [M].
- The published scores come from other serving software on server GPUs. They may not carry over to this engine.
- The expert result comes from a sample of experts and one adapter.
- The 1.25 scale was checked on weights, synthetic inputs and the runs of Section 7.1. No other scale was run on tasks.
- The writing speed of about 72 tokens/s was measured on both models, for short texts. The reading speed of 636 tokens/s was measured only on the Base model, with a 1,208-token prompt.
- We read key sections and tables of many papers, not every page, and ran none of their code. Several are recent preprints. For [31] we read only the abstract, and for [16] only the abstract and introduction.
- "Not found" means not found in our searches.

## 9. Conclusion

The case for an OpenCode adapter on a local machine is mainly **time**: fewer tokens for the same solved task. The case for a merge is convenience, and it still has to be shown on this model. The case for symbolic world models rests on one company's numbers, but the idea needs no change to the weights and can be tested with plain files and code.

In our first runs the base model at lower effort gave more of that saving than the adapter, for free. So lower the effort first. An adapter has to beat that on larger tasks to earn its place.

## References

1. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. https://arxiv.org/abs/2106.09685
2. Harness adapters for all (blog). https://huggingface.co/blog/harness-adapters-for-all
3. harness-hub, OpenCode adapter card. https://huggingface.co/harness-hub/Inkling-2-Mini-opencode-adapted
4. harness-hub, pi adapter card. https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted . Task files: https://huggingface.co/buckets/harness-hub/harness-adapters-trajectories
5. harness-hub, Codex adapter card. https://huggingface.co/harness-hub/Inkling-2-Mini-codex-adapted
6. harness-hub, Hermes adapter card. https://huggingface.co/harness-hub/Inkling-2-Mini-hermes-adapted
7. harness-hub, omp adapter card. https://huggingface.co/harness-hub/Inkling-2-Mini-omp-adapted
8. harness-hub, dsh adapter card. https://huggingface.co/harness-hub/Inkling-2-Mini-dsh-adapted
9. spheron, OpenCode adapter card and result files. https://huggingface.co/spheron/Inkling-2-Mini-opencode-adapted
10. nakranivaibhav, OpenCode RL adapter card. https://huggingface.co/nakranivaibhav/Inkling-2-Mini-opencode-rl
11. pragmaticcs, merged super-adapter card. https://huggingface.co/pragmaticcs/Inkling-2-Mini-Pi-Hermes-OpenCode-Codex-OMP-Merged-SuperAdapter
12. jstarks, Weight-Space Programming card. https://huggingface.co/jstarks/Inkling-2-Mini-Weight-Space-Programming
13. ukisai, Swift card. https://huggingface.co/ukisai/Swift-Inkling-2-Mini
14. harness-hub, Qwen4 OpenCode adapter card. https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted
15. Harness adapters at scale (blog). https://huggingface.co/blog/harness-adapters-at-scale
16. Le et al. Multi-Harness Reinforcement Learning for Coding Agents: Training Gains and Harness Dependence. https://arxiv.org/abs/2609.04518
17. Public training script for the Inkling adapters. https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/Inkling-2-Mini/async_grpo_harbor.py
18. Li et al. Scale-QLoRA: Code-Invariant Adapter Merging for Native 4-bit Microscaling LLMs. https://arxiv.org/abs/2609.04526
19. PEFT source, LoRA merge code. https://raw.githubusercontent.com/huggingface/peft/main/src/peft/tuners/lora/model.py
20. harness-hub, Qwen3.8-27B super-adapter card. https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter
21. Wu et al. Consolidating RLVR Capabilities Across Domains: A Deep Dive into Fusion Paradigms. https://arxiv.org/abs/2608.27409
22. Li et al. BACAM: Behavior-Aware Continual Agent Merging for Multi-Turn Interaction. https://arxiv.org/abs/2610.04966
23. Jeon et al. PReCache: Efficient KV Cache Sharing for Multi-LoRA Agents via Low-Rank Precomputation and Neutral Reconstruction. https://arxiv.org/abs/2609.34054
24. NeoCognition. Continual learning is world modeling (company blog). https://neocognition.io/blog/continual-learning-is-world-modeling
25. Yu Su. ApprenticeBench table for Inkling-2-Mini (company post). https://x.com/ysu_nlp/status/2135058003992940790 . Chart with thinking off: https://x.com/ysu_nlp/status/2135058008766107920
26. Yu Su. Public benchmark chart for Inkling-2-Mini (company post). https://x.com/ysu_nlp/status/2135058011626561784
27. Mirtaheri et al. Where Should LLM Agents Adapt at Test Time? In Context, in Weights, or Both. https://arxiv.org/abs/2611.19700
28. Wu et al. Not All Experience Belongs in the Weights: Component Routing for Self-Improving GUI Agents. https://arxiv.org/abs/2610.01787
29. Zhao et al. Neuro-Symbolic Synergy for World Modeling. https://arxiv.org/abs/2602.10480
30. Gloaguen et al. Evaluating AGENTS.md: Are Repository-Level Context Files Helpful for Coding Agents? https://arxiv.org/abs/2602.11988
31. Fan et al. VibeMemBench: Evaluating Memory Systems for Coding Agents on Real Repository Coding Tasks. https://arxiv.org/abs/2609.23570
32. SGLang pull request on Inkling-2-Mini LoRA. https://github.com/sgl-project/sglang/pull/53710
33. He. RD-ViT: Recurrent-Depth Vision Transformer for Semantic Segmentation. https://arxiv.org/abs/2605.03999
34. Feng et al. CoReLoop: Parameter-Efficient Controlled Recurrent Refinement for Audio Deepfake Detection. https://arxiv.org/abs/2609.19818
35. Patronus AI. Language steering and weight editing (company blog). https://www.patronus.ai/blog/language-steering-weight-editing
36. Zhu et al. Loop Dropout: Regularizing Shared Updates in Looped Language Models. https://arxiv.org/abs/2609.34218
37. Marchenko et al. Closing the Loop: Practical Training Recipes for Looped Language Models. https://arxiv.org/abs/2610.00673
38. llama.cpp issue on cache reuse after a LoRA change. https://github.com/ggml-org/llama.cpp/issues/30366
39. OpenCode documentation on compaction. https://opencode.ai/docs/compaction/
