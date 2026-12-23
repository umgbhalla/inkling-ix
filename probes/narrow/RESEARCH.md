# What could beat the existing Instruct drafter?

**Optimize the cost of each verification first.** On the M4 Max [S] the
existing Inco AI DFlash2 and copy policy delivered 135.9 tok/s versus
70.8 plain [M]. It advanced 4.27 tokens per target call [M]. Even a perfect
free source of first-pass guesses reached only 90.28 tok/s [M] on the
diagonal WaveFront schedule. That is evidence about these implementations
and the tested prefixes. It is not a limit on the chip.

This review covers single-request, greedy Inkling Mini Instruct. [M] marks
local measurements, [S] a source or setting, and [E] an estimate. External
speedups use their authors' own baselines. Code stays local and training is
outside this investigation. Local results and replay inputs are in the
sibling performance folder, under `drafters/{wavefront,loopspec,copyloop}`.

## What the measurements rule out

| Mechanism | What actually changed | Decision for this model |
|---|---|---|
| [WaveFront](https://arxiv.org/abs/2609.23033) | Different token positions share a core-layer call. The live rate was 67.61 tok/s [M]. | Cleaning up submission can plausibly help, but even the recorded perfect-guess control loses to the existing neural drafter. |
| [LoopSpec](https://arxiv.org/abs/2609.17184) and [code](https://github.com/kaist-flexml-lab/loopspec) | The extra proposal saved 24 sweeps [M]. Its gate and fork increased check-sweep time, ending at 65.32 tok/s [M]. | Retain the result as a control for future cheaper readouts. |
| [CopyLoop](https://arxiv.org/abs/2610.38822) and [matcher](https://github.com/dualverse-ai/copyloop/blob/75f802ee80cdc4e94bee31538e25870233d56b98/backends/thinking/sglang_recurrent/loopspec/lookup_chain.py#L18-L28) | Suffixes helped the repeated assertions on HumanEval/2 [S]. Short tails delivered 91.28 tok/s there but 67.44 overall [M]. | Keep ordinary cheap suffix lookup as a separate control. A shallow neural screen costs real work. |
| [One-loop P1](https://huggingface.co/tarat122/inkling-selfspec-p1-draft) | This is an adapter on a separate shallow copy of the target. Correct primary proposals rose from 444 to 477 out of 504 [M]. Live WaveFront dropped to 62.41 tok/s [M]. | The adapter is already tested. High agreement alone is insufficient. |

The baseline keeps a separate [Inco AI DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
network. It predicts a block and the target checks the prefix. The
[original DFlash paper](https://arxiv.org/abs/2602.06036) explains parallel
drafting. Use the local [drafter](../../engine/Drafter.swift) to determine
the actual feature taps and supported shapes. Its [pacing policy](../../engine/Draft.swift)
already uses confidence bins, width costs, pre-encoded checks and a rest period.

## Published weights and ports worth separating

* [Red Hat's checkpoint](https://huggingface.co/RedHatAI/Inkling-2-Mini-speculator.dflash2)
  uses different capture points and a different shape. The project now
  supports both files. In a separate paired series the [Red Hat port](https://github.com/umgbhalla/inkling-ix/commit/8eed77d3abb957876b1a4202af39cf4292871db8)
  took Python from 133.3 to 142.4 tok/s and reasoning from 112.2 to
  120.9 [S]. The [expert split](https://github.com/umgbhalla/inkling-ix/commit/513ce0853749dff17131a1b098c5fc9e483265c1)
  raised these to 145.4 and 125.9 tok/s [S]. These are the team's paired
  results. Subtracting the rate of a different run would confound the gain.
* The local DSpark port already tested a confidence-based cutoff. In its
  second comparison the paired Python rates were 66.8 plain, 97.5 DSpark
  and 111.2 DFlash2 tok/s [S]. On the coding turns the same order gave
  61.3, 74.5 and 92.3 tok/s [S]. Check time in the team's
  `inkling-ix-perf/drafters/dspark/README.md` includes the draft wait.
  Adding the reported draft time again would overstate the cost. Its long
  series was incomplete, so the small initial lead there remains open.
* [MLX-Dspark's Inkling page](https://arahim.dev/mlx-dspark/models/inkling-2-mini/)
  reports 72.2 versus 51.7 tok/s [S] for Inco AI and the bundled head.
  The [changelog](https://github.com/ARahim3/mlx-dspark/blob/main/CHANGELOG.md)
  separates generation-only and end-to-end results, and reports how close
  the cap choices were. Transfer the practice of recalibrating the verifier
  curve when the kernel changes. The framework, drafter precision and prompts
  differ from this study.
* [FlashRT's Apple instructions](https://github.com/flashrt-project/FlashRT/blob/main/docs/inkling2_apple_usage.md)
  distinguish a replay of decode arithmetic from a faster resident row mode.
  The second mode combines adaptive row counts with lookup. Require the same
  arithmetic contract before borrowing its headline time. [Splash](https://github.com/incoai/splash/blob/main/docs/performance.md)
  also changes target formats and hardware in its Inkling table.
* [DSpark self-distillation](https://huggingface.co/archmag3/Inkling-2-Mini-DSpark-drafter-selfdistill)
  is a separate proposal head. Its author explicitly did not test final output
  identity. A loaded tensor or an acceptance increase is not a correctness gate.

## Cost-aware verification with the current weights

[The speculative decoding algorithm](https://arxiv.org/abs/2211.17192)
allows wrong guesses to cost time without changing the chosen target path.
Here the reference is greedy. Stop at the first mismatch, use the target
ID and restore the causal cache cursor. This does not prove any particular
Metal implementation. All runtime comparisons belong in the isolated probe.

For a candidate prefix of length k, let p(i) be the probability that guess
i matches given that every earlier guess matched. Away from the output cap
and EOS, the expected number of committed outputs per round is [E]

```text
A(k) = 1 + sum[i=1..k] product[j=1..i] p(j)
R(k) = A(k) / elapsed_time_for_the_round(k)
```

Optimize committed outputs per wall millisecond. Use measured time for each
width, including work that could not be overlapped. Never sum nested clocks.
If a draft has already completed, its time is sunk for the current choice.
Include it when deciding whether to start another round.

| Research direction | What transfers | What needs a different experiment |
|---|---|---|
| [EVICT](https://arxiv.org/abs/2605.00342) | Use a measured verification curve and marginal acceptance to truncate expensive prefixes. | It targets trees. Test the simpler linear controller first against the already adaptive engine. |
| [LibraSpec](https://arxiv.org/abs/2608.08721) | A parallel drafter produces the whole block. Use predicted progress and check latency to price each additional position. | The replay below tests this objective with Inkling's confidence bins. It does not port the paper's iterative algorithm. |
| [SpecDec++](https://arxiv.org/abs/2405.19715) | Study when to stop proposing once rejection becomes likely. | The paper learns a prediction head and treats sequential drafting. Inkling's block has already been generated when the length decision runs. |
| [Throughput Oracle](https://arxiv.org/abs/2612.18604) | Include measured loop latency when choosing a draft tree. | The paper chooses a topology per state. The local calculation optimizes a full recorded continuation with only linear choices. |
| [EcoSpec](https://arxiv.org/abs/2607.12696) | More candidate positions can spread across different experts. Compare measured per-visit route unions with time. | Its predictor has cost. Future target routes are unavailable when choosing a width. Oracle route labels must never enter a live controller. |
| [AcceptMoE](https://arxiv.org/abs/2608.02989) | Separate position count, expert union, logical weight payload and actual DRAM traffic. | Restricting target routes changes the distribution. Exclude this from exact comparisons. |
| [DraftExpert](https://arxiv.org/abs/2607.24434) | Price the additional routed experts when extending a block. | The paper trains resident experts for an offloaded target. That memory setup differs from this machine. |
| [OPT-Tree](https://aclanthology.org/2025.tacl-1.8/) and [PACER](https://arxiv.org/abs/2602.01274) | Test the marginal value of a second path or a pre-check offline. | Each added node brings KV, masking and expert costs. A learned pre-verifier is a separate training project. |

## New looped-model work

* [LoopMax](https://arxiv.org/abs/2612.11533) and its
  [training code](https://github.com/haiquanlu/LoopMax) regroup several
  shallow-verified blocks before one deep check. It trains attention
  projections. Its published checkpoints do not establish Inkling compatibility.
* [LoopFlash](https://arxiv.org/abs/2612.26350) uses trained low-rank
  projections at temporary noise positions. Its [public repository](https://github.com/PKU-wsyao/LoopFlash)
  advertised forthcoming code when reviewed. A trained multi-position
  predictor has a different contract from the released P1 next-token adapter.
* [LoopAhead](https://arxiv.org/abs/2610.21594) and
  [OmegaLoop](https://arxiv.org/abs/2612.35519) rely on trained behavior
  at intermediate depth. Earlier [SPEED](https://arxiv.org/abs/2310.12072)
  explains why overlapping positions incur recovery work. Chaining the
  existing drafter immediately after the first loop would omit its later
  feature taps. Replaying a perfect shallow gate can only price an assumption.
* [EAGLE-3](https://arxiv.org/abs/2503.01840), [Medusa](https://arxiv.org/abs/2401.10774)
  and [LayerSkip](https://arxiv.org/abs/2404.16710) require suitable learned
  heads, predictors or target training. A theorem about greedy prefix
  verification cannot establish their acceptance on these weights.

## How much can the same guesses buy?

I used the local Red Hat calibration dumps for code, prose, chat, grade-school
math and competition math. Each continuation contained 400 outputs [S].
The prompt supplies the first, leaving 1,995 output positions overall [M].
These are calibration texts. The confidence bins have already seen them.
The results below are offline estimates, separate from both live HumanEval
and the new kernel measurements. There is no copying, rest policy, cold
encoding penalty, prefill charge or EOS truncation in this model.

The [replay](bound.py) counts exact consecutive matches at every position.
An eligible check takes the known anchor and up to 7 proposals [S].
For k proposals and r correct guesses, the advance is 1 + min(k,r) [S].
With fewer than 8 outputs remaining [S], the engine uses single steps.
The price inputs in milliseconds [S] are the earlier Instruct calibration
curve from the team's Red Hat replay and the more expensive table stored
in [DraftPace](../../engine/Draft.swift). Each neural call costs 2.45 ms
[S] except in the free controls. The values come from the earlier study.
They do not encode the newer split-kernel timings.

| Input positions [S] | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Instruct calibration [S] | 14.26 | 20.48 | 23.05 | 25.23 | 28.10 | 30.41 | 32.63 | 35.29 |
| Engine table [S] | 15.10 | 20.20 | 24.00 | 27.70 | 31.20 | 34.50 | 38.00 | 40.80 |

| Decision | Instruct curve, tok/s [E] | Engine table, tok/s [E] |
|---|---|---|
| Plain | 70.13 | 66.23 |
| Always check all proposals | 91.78 | 80.17 |
| Red Hat confidence bins, all widths ready | 110.18 | 101.14 |
| Same confidence rule repriced to the active curve | 109.04 | 101.14 |
| Maximize expected tokens per round millisecond | 109.66 | 101.95 |
| Longest correct prefix, skip a known miss | 137.54 | 128.00 |
| Cheapest full path, recorded guesses | 142.06 | 131.11 |
| Cheapest full path, recorded guesses free | 152.29 | 139.77 |
| Cheapest full path, perfect guesses | 211.75 | 184.75 |
| Cheapest full path, perfect guesses free | 226.47 | 195.86 |

The last five rows [S] can see the future. A controller cannot use these
answers during inference. Even a free drafter with the recorded hits only
raises the modeled optimum by 7.2% [E]. Making more consecutive guesses
correct offers more room in this model. The perfect row changes the quality
of predictions. It would require a different predictor to realize.

The engine chooses the width with the greatest expected time saved relative
to plain decoding. The rate rule compares expected outputs divided by the
sum of check and draft costs. Both rules price a proposal that has already
run. Both use the same confidence bins and pay for a neural call even when
they check only the anchor. The rate rule beat repricing alone by less than
1% [E] under both curves. It also lost to the original confidence rule on
the Instruct curve. A policy change on this evidence would be premature.

**Why an optimal schedule can skip a correct guess.** At output offset
38 [S] of the prose trace the next three hit lengths were 1, 2, 1 [M].
Checking the longest available prefix twice moves forward by 2 + 2 outputs
for 45.86 ms [E]. A plain step followed by a longer check advances the
same 1 + 3 outputs in 39.76 ms [E]. Both paths reach the identical cursor.

For a fixed trace, the greedy target has the same history at each cursor.
The model assigns a fixed nonnegative price to each choice. Set the terminal
cost to zero and evaluate all earlier cursors backwards. Each choice adds its
price to the best cost at the resulting cursor. Every move advances, so
induction gives the cheapest complete path for this model. The
[tests](test_narrow.py) compare that recurrence with exhaustive enumeration.
This is a conditional bound. Hardware time also depends on routing, prompt
length, preparation, cache state and clock speed.

The local evidence folder `inkling-ix-perf/drafters/narrow/model` holds
the matched lengths, rounded confidences, hashes of the source dumps, full
chosen paths and per-text results. Recompute with
`python3 -B probes/narrow/bound.py FOLDER` on a copy containing `hits.json`.

The [team's two-drafter replay](https://github.com/umgbhalla/inkling-ix/blob/ae8c98e/probes/speculation/two_drafters.py)
tests the cost of running both published models before choosing one line.
An additional offline check uses the same full continuation lengths as the
table above and an Inco AI charge of 3.40 ms [S]. Always paying for both
networks on a neural round limits even the best answer-aware schedule to
138.27 tok/s [E]. Choosing a single network in advance with full knowledge
of both outcomes gives 150.65 tok/s [E]. The corresponding Red Hat-only
optimum is 142.06 tok/s [E]. These compare optima with optima. They
cannot establish that any online rule can select the better network.
The separate `dual.py` and input digests in the evidence folder record
this sensitivity check. The team's replay uses its own host charge and
terminal convention, so its absolute rates are a different comparison.

## Hardware and benchmark transfer

* [MegaBlocks](https://arxiv.org/abs/2211.15841) motivates making route
  groups explicit. Its training results cannot determine small-group
  performance here. The local [planner](../../engine/kernels/moe.metal)
  already partitions expert work. A tile can span 16 users [S]. The paired
  row kernel shares an input across 32 output rows [S], a different axis.
* [Apple's command buffers](https://developer.apple.com/documentation/metal/mtlcommandbuffer)
  and [GPU indirect commands](https://developer.apple.com/documentation/metal/encoding-indirect-command-buffers-on-the-gpu)
  support pre-encoding experiments. [Mirage's persistent scheduler](https://arxiv.org/abs/2512.22219)
  is CUDA work. A global spin barrier on Metal would require a separate
  progress and memory-order argument. Prefer a bounded dispatch with audit
  points. The local [megakernel review](../../docs/research/megakernels.md)
  records failed fusion and synchronization experiments.
* [Apple optimization study](https://arxiv.org/abs/2610.31479),
  [consumer speculation study](https://arxiv.org/abs/2607.17283) and
  [FusionML](https://arxiv.org/abs/2607.22785) explain why precision,
  buffering, device and phase matter. CPU and GPU sharing a memory system
  is not evidence of efficient cross-device overlap. The [Inkling hill climb](https://huggingface.co/blog/inkling-2-mini-inference-hillclimb)
  is useful for controls and route accounting. Its NVIDIA bandwidth model
  does not measure M4 Max DRAM bytes.
* [HumanEval](https://github.com/openai/human-eval) is a functional test
  suite. Here its prefixes only test speed and identity. [Spec-Bench](https://aclanthology.org/2024.findings-acl.456/)
  and [LongSpec](https://arxiv.org/abs/2510.07535) motivate task and context
  stratification. A [production-engine evaluation](https://arxiv.org/abs/2601.11580)
  reinforces that single-stream results and throughput under load are different questions.
  Preserve fresh code, repetitive code, prose and reasoning as separate strata.

## Decision rule

The observed stock time was 7.36 ms per decoded token [M]. At that cost a
round that commits only one token must finish in under 7.36 ms [E]. At
unchanged 4.27 tokens per check [M], improving the stock rate by 5% [S]
requires a whole round below about 29.9 ms [E]. The check-only experiment
uses its own 5% time-reduction gate [S]. It cannot establish a live speedup
until the integrated drafter and pacing policy are measured again.

## Experiments ranked by likely value

These rankings are estimates [E]. The [new measurements](RESULTS.md) rule
out shipping the tested kernel edits. Keep the Red Hat port and expert
split as the control for any new experiment.

1. **Measure the remaining proposal errors on held-out text.** Compare the
   published drafters at identical cursors on fresh code, prose, reasoning
   and long chat. A cheap rule that runs only one could help if the errors
   differ by domain. Test it against always using Red Hat on separate
   held-out requests. The calibration optima give little support for a
   policy that always runs both.
2. **Isolate the NVFP4 expert data path.** The up and down projections
   accounted for 90.6% of the increase in sampled time between widths 4
   and 8 [M]. Replay captured routes and identical activations with the
   original kernel, packed reads plus a checksum, and a pre-expanded
   resident tile. The last two are timing controls only. Preserve the
   original output order for any live candidate. A change limited to the
   NVFP4 part would need roughly 12% less time there [E] to clear the
   width-8 gate [S]. The small unpack rewrite fell short.
3. **Measure the value of avoiding a second check at long context.**
   Compare the same Red Hat verifier on matched short and long prefixes,
   with the same candidate widths and committed outputs. Separate the cost
   of attention from changes in expert selection. Only test split KV work
   if the measured increase in attention justifies the extra reduction.
   The earlier long-prompt comparison tied and the code-prefix results
   give no estimate of deployment gains on long chat.

The confidence-only replay offers little reason to replace the existing
controller. The free WaveFront control also leaves a large gap to the
working Instruct drafter. Neither result justifies a new training run.
