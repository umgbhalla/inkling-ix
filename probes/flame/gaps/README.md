# Draft and plain gaps

This lab times the writer with its normal queue, encoder order, copy
drafts, adaptive rests and checks prepared ahead of time. The build copies
Writer.swift and Drafter.swift into a temporary directory and adds timing
and a GPU budget check. It uses the shared stock library and data under
`engine/build-instruct`. Keep the source and stock build on the same revision.

## Run

At the repository root, build the Swift host and run its CPU fixture [S].

```sh
bash probes/flame/gaps/build.sh
python3 -B probes/flame/gaps/test_report.py
```

The GPU coordinator runs this command with the target and Red Hat drafter
paths in the environment [S].

```sh
python3 -B probes/flame/gaps/run.py FL-gaps "$MODEL" "$IX_DRAFTER"
```

Every GPU command runs separately through `probes/harness/ixprobe`, with
the GPU and memory leases, one repetition, a 45 s timeout and the
harness's 3 s rest [S]. The budget check runs before each command. After a
thermal pause rerun the same command. The driver reuses existing receipts
only if the executable, library, head data and model file identities match.
Use a fresh label for a new experiment.

The driver uses `engine/tests/data/chat.ids`, `probes/instruct/inputs/he2.ids`
and `probes/instruct/inputs/mt121.ids`. For each, stock greedy generation
with drafting off supplies the reference in calls of 65 and 64 tokens [S].
The second prompt includes the entire first answer. The lab compares every
output ID against this reference before emitting a CSV. The first pick is
already available at prompt completion. Asking for 129 tokens gives 128
plain decode steps [S]. The plain run uses the chat fixture.

The neural runs cycle through the same prompts. Each burst ends at the
requested count or after accounting for 1.80 s [S] of command buffer time
including prompt and draft work. In the latter case the lab compares the
completed prefix. A burst at or above 2 s [S] fails. The harness records
each run under `probes/results/clean`. Only clean timing receipts enter
the summary. Stop at the first burst with at least 200 adjacent neural
pairs in aggregate, with a safety limit of 24 bursts [S]. Insufficient
data fails the report.

## Interpret the rows

The lab reads timestamps at the existing waits and records numbers in
reserved arrays. It captures each completed draft before the next
deferred draft replaces its command buffer. CPU start time includes
committing a pending draft or starting a fresh one. It overlaps the
check-to-draft gap. Do not add it to that gap. A prepared check can come
from the position-free pool or a position-specific encoding.

The neural table has one row per neural draft and its own check, including
a choice of zero guesses. `k` is the number checked, `accepted` the matching
prefix, and `kept` that prefix plus the correction. `prepared` records
whether the writer found the chosen guess count at the correct position.
Its cost uses this row's draft end and check start. The forward columns
show the following draft and check only if the check command buffers were
consecutive in the writer retirement log. A copy check, a plain step,
maintenance or the end of the burst breaks the pair. Forward gaps stay
empty at such boundaries. Timestamps are absolute seconds. Durations are
milliseconds. Round time runs from check start to next check start.
Plain gaps start at the previous command's GPU end, including the final
prompt command for the first step.

Regenerate the two CSV files in `probes/flame/gaps/build` and the report [S].

```sh
python3 -B probes/flame/gaps/report.py FL-gaps
```

The report prints medians, nearest-rank p90, sums and means. The two-gap
sum uses the same adjacent pair for both gaps. Below each registered
limit, close the item. At or above it the idea needs a separate experiment.

| Item | Statistic | Limit in ms [S] |
| --- | --- | ---: |
| GPU accept | Median check end to next draft start | 0.25 |
| Encode the draft earlier | Median CPU time in Drafter.start | 0.10 |
| Prepare every count | Miss fraction times the difference between miss and hit medians | 0.30 |
| Prepare the first plain step | Final prompt end to first decode start | 0.50 |
| Steady plain decode | Median of the later gaps | 0.05 |

A missing hit or miss population leaves the prepared-check comparison
inconclusive. No timing here demonstrates an end-to-end speedup.

## Long prompt

Use the same Instruct weights and 10000-token prompt as the saved
`FL-11k-plain` run [S]. After building the host, the GPU coordinator
sets `PROMPT`, `MODEL` and `IX_DRAFTER` and runs [S]

```sh
for mode in long long-plain; do
    bash probes/flame/gaps/long.sh "$mode" "$PROMPT" || break
done
```

Both modes use capacity 11000 and IX_REST=3 [S]. The first pick is
available at the end of Writer.read. The wall clock starts at entry to
read, after loading weights and constructing the engine. The report
subtracts the measured duration of the explicit rests for the second
time-to-first-token figure. The final rest before decode belongs to
neither figure. Prompt GPU time sums the completed prompt buffers.

The long mode stops after 10 neural rounds [S]. It retains copy drafting
and adaptive plain steps. Each row gives the anchor position, guesses
checked, guesses accepted, and tokens kept including the correction.
The generated count also includes the first pick and any intervening
copy or plain outputs. Draft and check durations use GPU timestamps.
The gap runs from draft completion to check start on the GPU. Wall time
starts before submitting the draft and includes waiting, selection,
check submission, acceptance and pace update. Prepared and deferred
mark reuse of the check encoding and draft encoding respectively.

The plain control requests the first pick and 10 more tokens [S]. Both
modes compare the common prefix against the 48 reference IDs [S]. The
report gives the compared length. Ignore timings from contaminated runs.
