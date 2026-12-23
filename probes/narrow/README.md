# Narrow Instruct verification on M4 Max [S]

This probe measures a full target check for one greedy request. Width counts
input tokens in that request. Each input uses the actual next ID from the
archived plain run. Width includes the committed anchor. All candidate paths
capture the Red Hat drafter's target features. The drafter itself never runs
during a timed check. Do not use reciprocal check latency as generation speed.

**L4 measured [S].** These are experimental scratch variants. Comparisons
with the stock Metal control establish agreement only on the tested inputs.
None of them is enabled for production or certified against the CPU spec.

[Measured results](RESULTS.md) give the decision and timing ranges.
[Research and sources](RESEARCH.md) cover the proposed approaches and the
existing adaptive policy. The control engine comes from the Red Hat port
at `ce6ec7e` [S], including the fix that pads the first split expert tile.
The full engine tree must match that revision. The target uses the published
Instruct checkpoint, the existing packed dense tables, NVFP4 and MXFP8
experts, and the normal greedy head. Compilation disables fast math.

## How the check works

1. Load the same prompt and confirm its first output against the saved plain
   response. Warm a stock check, then each candidate. Every check overwrites
   the same suffix. Causal reads cannot see later positions. The convolution
   and local KV rings retain the required history at these short widths.
2. In a separate diagnostic run, sample GPU encoder timestamps and record
   routed expert IDs at every layer visit. Count the union of timestamp
   intervals, assigning overlaps to the interval that started first. A pass
   with different operations gets one label. Splitting the command changes
   dispatch and overlap. Only compare stage shares within these runs.
   A conditional output-head grid can be empty, in which case a pass can
   lack a useful timestamp. For screened heads the [supplemental profile](screen.sh)
   samples gather, fallback and final pick as a group, preserving the same
   buffer barriers. The same timestamp and state checks apply to that group.
3. Rotate the timed arm order and reverse it on alternate invocations. Time
   from `prepare` through command completion. Use command-buffer timestamps
   for GPU duration. The encode interval sits inside the wall interval.
   Paired savings use the stock check from that prompt, width and repetition.
4. Check every greedy ID after timing. Before and after the timed blocks, hash
   keys, values, convolution histories, generated IDs, the next-token buffer,
   residual and expert outputs, gates, selected IDs and captured features.
   For widths at least 4 [S] also hash all dense logits. The shorter check
   uses a screened head. A separate layer pass compares the complete up and
   down outputs and routing data at every visit. Require exact matches.
5. Count each expert only once per layer visit when computing the route union.
   An expert with over 4 users [S] gets another tile. The repeat-visit
   statistic counts current experts seen on the preceding pass through that
   physical layer. The same-token statistic requires the same token as well.
   These are opportunities to reuse data. Neither count measures DRAM traffic.

## Changes in scratch

| Arm | Change |
|---|---|
| base | Current split planner and kernels |
| fold | Move the common power of two from each NVFP4 unpack to the scale |
| shuffle | Replace the threadgroup spill and barrier with ordered SIMD shuffles |
| classes | Plan exact user counts and specialize each count, increasing dispatches |
| combined | Apply fold and classes together |

The [earlier thin-tile experiment](../../packets/E-THIN-EXPERTS.md)
already skips arithmetic on padded users. The [row study](../results/ENGINE-THIN-EXPERT.md)
already chose the current unroll and row counts. The classes variant tests
moving the final choice from a conditional in each threadgroup into the
planner. Its extra dispatches can cancel the savings.

All constants and indices below are settings [S]. Keep the 8 partial sums in
the original order. The exact-count planner is only enabled after prefill,
at widths 2 through 8. Stock splits 5 through 8 users into 4 and a remainder.
The variant emits at most two tiles per expert. Only the class of 4 can have
two tiles for the same expert. Each tile has 16 initialized entries.
The offline test enumerates all presence masks for these widths.

The [CPU check](scale_check.py) reads the real FP32 per-expert scale
parameters. It tries all 256 possible scale bytes and all 16 possible
signed nibbles [S] for both projections in each NVFP4 layer. It compares
the bits of the dequantized FP32 value, including signed zero. This tests
the scale transformation independently of accumulation and scheduling.
It does not establish how a particular GPU compiler lowers the expressions.

## Reproduction

Use the linked D-NARROW worktree, the matching frozen engine and an empty
directory outside the repository. Get the prompt and plain answer IDs from
`inkling-ix-perf/drafters/wavefront/{inputs,gold}` or a matching
D-PIPELINE study. The default guard is `probes/pipeline/guard.py` in the
primary checkout. If that checkout predates D-PIPELINE, set `IX_GUARD` to
the archived copy. The default model paths and override variables are in
[trial.sh](trial.sh). Keep the original Instruct table directory and Red Hat
rough head.

Use the shared GPU baton, the repository budget check and short leased runs.
Wait for nominal temperature and a free GPU before each command. Leave
cooling time between trials. Run one command at a time. Use a Python
environment with NumPy for the scale check. All numeric arguments are
settings [S].

```sh
lab=$(mktemp -d "${TMPDIR:-/tmp}/ix-narrow.XXXXXXXX")
data=../inkling-ix-perf/drafters/wavefront
probe=probes/narrow/trial.sh
python3 -B probes/narrow/test_narrow.py
"$probe" "$lab" "$data" build-a build
"$probe" "$lab" "$data" pin-a pin
PYTHON="$(command -v python3)" "$probe" "$lab" "$data" scales-a scale
"$probe" "$lab" "$data" profile-a profile he0 4,8 0 1
"$probe" "$lab" "$data" profile-b profile he2 8,4 1 1
"$probe" "$lab" "$data" layers-a layers he0 4,8 0 1 fold shuffle classes combined
"$probe" "$lab" "$data" layers-b layers he2 8,4 1 1 fold shuffle classes combined
"$probe" "$lab" "$data" pair-a ab he0 4,8 0 3 fold shuffle classes combined
"$probe" "$lab" "$data" pair-b ab he0 8,4 1 3 fold shuffle classes combined
"$probe" "$lab" "$data" pair-c ab he2 4,8 2 3 fold shuffle classes combined
"$probe" "$lab" "$data" pair-d ab he2 8,4 3 3 fold shuffle classes combined
"$probe" "$lab" "$data" screen-build screen
"$probe" "$lab" "$data" screen-he0 profile he0 2 0 1
"$probe" "$lab" "$data" screen-he2 profile he2 2 1 1
"$probe" "$lab" "$data" small-a ab he0 2 0 3 fold shuffle classes combined
"$probe" "$lab" "$data" small-b ab he2 2 1 3 fold shuffle classes combined
"$probe" "$lab" "$data" layers-c layers he0 2 0 1 fold shuffle classes combined
"$probe" "$lab" "$data" layers-d layers he2 2 1 1 fold shuffle classes combined
"$probe" "$lab" "$data" pin-b pin
python3 -B probes/narrow/analyze.py "$lab"
```

Use unique tags. Preserve rejected attempts and repeat contaminated trials
under another tag. Check all hashes and clean flags before comparing times.
The command generates only local evidence and scratch files. It never writes
to an engine build folder. Only the control and variant kernels that differ
are swapped between measurements. The comparison gate is a 5% reduction
in the median paired wall time [S], followed by confirmation across prompts,
exact state checks and a separate integrated measurement before deployment.
The main build is pinned again at the end. The supplemental host's source
and binary hashes are in the screen build log. All offline steps other
than the scale check use only the Python standard library.
