# D-PIPELINE | Can different loop passes share a step?

This is a local research probe for Inkling Mini Instruct on Apple silicon. It uses
the stock Metal library and the stock greedy output rule. It adds no inference
flags or weights to the production engine. Run the probe outside the engine build
tree, with one request at a time.

**L4 measured [S].** These are isolated research schedules with empirical
checks against the same greedy Metal engine. They add no exact-mode claim.
The P1 path changes only the proposer. All committed outputs still come
from the full unadapted target. See [results](RESULTS.md) for the actual
timing and test scope.

## Schedules

| Plan | Proposal | Verification |
|---|---|---|
| [WaveFront](https://arxiv.org/abs/2609.23033) | Read a shallow pass and start its child immediately. | Commit the deepest readout. Discard descendants on a miss. |
| [LoopSpec](https://arxiv.org/abs/2609.17184) | If the next pass disagrees with the shallow choice, run its alternative in a separate cache. | Keep the matching branch, or restart with the deep token. |
| [CopyLoop](https://arxiv.org/abs/2610.38822) | Extend a predicted head from an earlier suffix. Screen the copied tail at the shallow pass. | Read the surviving block at full depth. Stop at its first disagreement. |

The single-proposal LoopSpec schedule coincides here with WaveFront. The named
LoopSpec arm uses its additional gated proposal. The default draft depth is 1 [S],
the alternative is at depth 2 [S], and only depth 3 [S] can emit text. Greedy
decoding makes the gate a comparison between token IDs. CopyLoop follows the
[reference lookup](https://github.com/dualverse-ai/copyloop/blob/75f802ee80cdc4e94bee31538e25870233d56b98/backends/thinking/sglang_recurrent/loopspec/lookup_chain.py#L18-L28).
It uses the most recent match at the longest suffix length from 4 down to 1 [S].
Tested copied-tail limits are 2 and 6 [S]. The longest chain occupies 21 token
positions [S]. These policies run on this model's layers and precision, with no
training or new learned heads.

## Execution and state

Each column below is one physical trip through the core. A letter identifies
one token position. The diagram assumes correct guesses [S].

```text
                sweep
              a  b  c  d  e  f
first pass    A  B  C  D  .  .
second pass   .  A  B  C  D  .
third pass    .  .  A  B  C  D
```

[Schedule.swift](Schedule.swift) advances the causal frontier.
[EngineSweep.swift](EngineSweep.swift) batches each new prelude, then all core
rows, then the required output rows. [MixedVisit.swift](MixedVisit.swift) shares
the dense products and routed expert planner at each physical core layer
6 through 17 [S]. Attention, convolution and cross-pass controllers retain
their own visit and position. A second, independent owner holds the first-pass
history during a fork. Only a correct fallback changes the selected owner.
The probe copies that history when forking, so the fallback is not free.

A block keeps the embedding, prelude and the last pair of core residuals.
After rejection, every affected pass resumes at the corrected cursor. Its
first write replaces the invalid row before it can be read again. At most
21 live positions [S] plus 3 prior inputs [S] fit the 32-entry convolution
ring [S]. The 1,280-row local KV ring protects a 1,024-token window [S].
P1 adds at most 7 separate first-pass rows [S] on its own history. It does
not increase the span of positions written to the verifier's rings.

| Readout | Exact work performed by the probe |
|---|---|
| `coda` | Run layers 18 through 23 [S] on the shallow path as well as on the full path. Each depth has its own coda history, primed on the prompt. |
| `direct` | Use the attention-residual query and final norm on the embedding, prelude and core outputs. Only the full verifier runs the coda. |
| `p1` | Use the [published P1 adapter](https://huggingface.co/tarat122/inkling-selfspec-p1-draft) on a separate prelude, shallow core and coda. Share unchanged products and split the 5 modified attention matrices per layer [S]. Always advance the unmodified verifier in parallel. |
| `free` | For a timing control only, skip shallow coda and output computation and provide recorded greedy guesses. The verifier still computes every committed ID. |

`--oracle` replaces only the proposals with recorded plain tokens. With
`coda` or `direct` the probe still pays for those readouts. With `free` it
measures how much time remains even if a correct predictor costs nothing.
Neither control can generate a new answer unaided. CopyLoop still has to
source actual copies from its suffix table.

## Measurement

The reference is the unmodified `engine/build-instruct/ix` in the primary
checkout. Plain sets `IX_DRAFT=0` [S]. DFlash2 sets `IX_DRAFT=1` [S]
with the published neural weights and the existing adaptive copy policy.
The same native Metal library, head table, dense layout, precision and prompts
feed the probe. No new Metal code is compiled. The build concatenates the
extensions with a scratch copy of Engine.swift so they can use its private
dispatch helpers. [instrument.py](instrument.py) adds timers and a post-run
state hash to a separate scratch CLI for diagnostics only.

The prompt supplies the first generated token. Each rate divides the sum of
the remaining tokens by total decode wall time, including host decisions,
rejections, encoding, waits and draining. The stock CLI prints the rate to
one decimal place [S], so [results.py](results.py) reconstructs its elapsed
time at that precision. A check means a target step producing definitive
tokens. A sweep may have no check, or it may guess and verify together.
For default-depth runs, total sweeps equal checks plus 2 for startup [S],
2 for each full reset [S], and 1 for each winning fallback [S].
The audit checks this identity independently on every complete run.

The pipeline reports time per guess-bearing sweep and time per check-bearing
sweep. These sets overlap. Never add the means. Fill sweeps and check sweeps
are disjoint. The separate `detail` group splits GPU timestamps at the prelude,
core, coda and head. The stock diagnostic times neural invocations from
start through finish, including concurrent CPU preparation, and speculative
checks from submission through commitment. Its check timer excludes scalar
steps. Throughput always uses the unsplit, live executions.

[State.swift](State.swift) hashes only future-visible verifier KV and convolution
rows at the committed cursor, after stopping the clock. The audit compares all
output IDs including the first and terminal tokens, even in discarded timing
runs. The comparison is with this greedy engine. It is a measured test and
carries no proof of upstream or general floating-point equivalence.

## Reproduce

Use the linked worktree at the recorded revision, with the existing Instruct
build, model, DFlash2 file and the sibling performance folder. Python, uv,
Xcode and the recorded prompt files are required. Set `IX_LONG_INPUTS` if the
SpecBench files moved. All numeric command arguments below are settings [S].

```sh
lab=$(mktemp -d "${TMPDIR:-/tmp}/ix-pipeline.XXXXXXXX")
bash scripts/budget.sh &&
  probes/harness/ixprobe pipeline-prepare-unique --lease cpu,mem --repeat 1 --timeout 480 -- \
    taskpolicy -b nice -n 19 bash probes/pipeline/prepare.sh "$lab"
py="$lab/venv/bin/python"
"$py" -B probes/pipeline/series.py "$lab" he r --prompts he0 --arms plain
"$py" -B probes/pipeline/series.py "$lab" ideal p --prompts he0 --arms wavefront-coda wavefront-free
"$py" -B probes/pipeline/series.py "$lab" he r
"$py" -B probes/pipeline/series.py "$lab" detail d
"$py" -B probes/pipeline/series.py "$lab" he v --prompts he1 --arms plain dflash2 copyloop-p1-6
"$py" -B probes/pipeline/series.py "$lab" ideal p
"$py" -B probes/pipeline/series.py "$lab" gate g --arms plain dflash2 wavefront-coda loopspec-coda copyloop-coda-2 wavefront-p1 loopspec-p1 copyloop-p1-6
"$py" -B probes/pipeline/audit.py "$lab" "$lab/report"
```

The seed plain run supplies the oracle. Use distinct probe names in a new
workspace. Repeating a group with the same prefix in the same scratch directory
resumes that group. The protocol reverses the order on alternate prompts.
All GPU jobs run through `ixprobe --lease cpu,gpu,mem` after the budget and
thermal checks. A dirty attempt is saved and repeated. Only the first clean
run passing the extra guard in each cell enters timing. Hash inputs with
[pin.py](pin.py). Compare the manifest and inspect the clean column before
combining data from different sessions.

The `gpu_dip` flag records a sample at or below 10% utilization between
samples at or above 80% [S]. This post-run diagnostic was added after seeing
an interruption. It does not affect any timing selection. Give any sensitivity
repeat its own prefix so it cannot replace a slow timing.

[HumanEval](https://github.com/openai/human-eval/blob/463c980b59e818ace59f6f9803cd92c749ceae61/data/HumanEval.jsonl.gz)
uses raw problems 0 through 3 [S], with 128 output tokens [S].
Stop losing arms when the timing breakdown explains their loss. Only surviving
arms proceed with the same controls to the 10
[MT-Bench coding first turns](https://github.com/lm-sys/FastChat/blob/b494d0c6b4e7935f1764f8439e75da3e66beccc7/fastchat/llm_judge/data/mt_bench/question.jsonl#L41-L50) [S]
and the selected SpecBench sessions. Of the original 12 sessions [S], the
coordinator withdrew s3, s7 and s11 [S] because of heat. The remaining
sessions use stop ID 200006 and a cap of 256 tokens [S]. These tests concern decode speed and identity of
greedy tokens. They do not score solution quality or run generated code.
