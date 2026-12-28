# Short-check expert planning

The router selects distinct experts for each token. The short planner
stores up to 64 selected IDs [S] in shared memory. Each of the first
128 threads [S] owns one expert. Its two masks identify matching items
by `token * 8 + slot` [S]. Clearing the lowest bit first preserves token
order. The planner uses neither atomic updates nor per-expert nibble tables.

| Users [S] | Tiles in the existing layout |
| ---: | --- |
| 0 | None |
| 1 or 2 | One pair |
| 3 or 4 | One quad |
| 5 or 6 | One quad followed by one pair |
| 7 or 8 | Two quads |

The prefix sum packs the two counts into a uint. Neither field can
overflow its 16 bits [S]. Within each class the order is expert ID,
then tile number. The last live item fills unused entries through
index 15 [S]. The planner writes all four grid triples, including
empty grids, and leaves every inactive tile untouched.

The fused version uses one SIMD group per token to run the original router.
Within one threadgroup it shares the winning IDs through a barrier before
the mask scan. All lanes reach both barriers, including lanes with no expert
to write. The output IDs, mixture weights and tile ABI stay unchanged.

## Isolated control

`FL-astra-plan` used the full recorded traces for widths 4 and 8 and
prefixes of the width 8 trace for other widths from 2 to 8 [S]. Synthetic
logits force the recorded order. Additional cases cover all tokens sharing
the same experts, disjoint experts, exact ties, randomized routes and
empty grids. The separate and fused versions matched all compared bytes in
both runs [M]. This includes the IDs, gamma, the complete tile allocation,
its untouched padding and the indirect grid. The empty case exercises only
the standalone planner, including zero tokens and sentinel IDs.

The following paired savings are in us per visit [M]. Each order compares
the original route and plan against the fused dispatch, including the final
buffer barrier. Both receipts have competing CPU load. These timings do
not establish a clean engine improvement.

| Width | Run 1 AB | Run 1 BA | Run 2 AB | Run 2 BA |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3.13 | 2.92 | 3.17 | 3.06 |
| 4 | 3.32 | 3.03 | 4.05 | 3.78 |
| 8 | 3.25 | 3.28 | 5.91 | 5.48 |

The first screen missed 6 us [S]. Its assumed baseline of 24.6 us [E]
came from skipping the planner, which leaves stale tiles for subsequent
expert work. The paired standalone kernels measured 4.61 and 8.24 us
for the original width 8 planner on these dirty runs [M]. The coordinator
registered a separate full-check test before running it.

## Whole-check decision

The Cut variant uses the engine at `98d5535` [S] with all previous changes
enabled in both arms. It replaces only route and planning at widths 2 to 8
[S]. The untimed comparison captures every visit's IDs and mixture weights
for all tokens, the full tile allocation and the grid. Cut compares final
states, generated IDs, history and KV. Each timed pair executes live routing
without pinning. Width 8 must save at least 0.10 ms in both order medians
on two clean runs [S]. Any mismatch rejects the kernel. Width 4 is reported
separately. The check starts at position 1160 with 256 tokens of prompt
materialized [S]. Unfilled earlier cache rows are identical for both arms.

Build the CPU hosts and shaders at the repository root [S].

```sh
bash probes/flame/astra/build-plan.sh
bash probes/flame/astra/build-plan-cut.sh
```

The GPU coordinator uses the shared harness [S].

```sh
p=probes/flame/astra/build
probes/harness/ixprobe FL-astra-plan --repeat 2 --timeout 90 --lease gpu,mem -- "$p/plan"
for n in 8 4; do
  probes/harness/ixprobe FL-astra-plan-cut-$n --repeat 2 --timeout 90 --lease gpu,mem -- \
    env CUT_READ=256 IX_LIB="$PWD/$p/short/ix.metallib" "$p/short/cut" \
    "$HOME/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors" \
    "$p/ids$((1160+n))" "$n" pair 12 0 1 plan || break
done
```

## Result

All runs of `FL-astra-plan-cut-8` and `FL-astra-plan-cut-4` were clean.
Every comparison passed the per-visit and final-state checks [M].

| Width [S] | Run [M] | Old ms [M] | New ms [M] | AB saved ms [M] | BA saved ms [M] | Faster pairs [M] |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 35.525 | 35.360 | 0.100 | 0.100 | 10/12 |
| 8 | 2 | 35.425 | 35.325 | 0.119 | 0.097 | 11/12 |
| 4 | 1 | 26.768 | 26.714 | 0.051 | 0.037 | 9/12 |
| 4 | 2 | 26.688 | 26.671 | 0.050 | 0.050 | 11/12 |

Reject the fused planner. The second BA result of 0.097 ms [M] at
width 8 missed the registered 0.10 ms floor [S].
