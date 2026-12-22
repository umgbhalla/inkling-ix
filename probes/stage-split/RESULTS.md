# Stage split, 256-token prompt step, main 08b67cf [M]

Base model, `engine/tests/data/prompt.ids` doubled, cap 2304, chunk 256, heads 1, matching the old
hyperion stage setup (`prefix.ids` = prompt.ids). Engine `Profile` mode; no new kernels. Two clean
ixprobe runs per start (a/b); stage sums agree within ~1%. Categories use the old hyperion bucket
rules (with `rowpair_`/`plan_rowpair` added); "rest" is controllers, norms/residual-attention, routing,
glue, head. Gap = span - stage sum is profile-mode encoder-split overhead.

## Profile-mode stage split (ms per 256-token step)

| Start | Experts | Dense | Attention and cache | Rest | Stage sum | Gap | Span |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (start of text) | 201.69 (201.47..201.91) | 77.49 (77.25..77.73) | 17.03 (16.99..17.07) | 43.28 (43.07..43.48) | 339.49 | 16.24..38.78 | 355.50..378.49 |
| 1280 (full 1024 window) | 190.98 (188.85..193.11) | 72.71 (72.27..73.15) | 100.62 (100.57..100.68) | 42.78 (42.70..42.85) | 407.09 | 17.09..17.54 | 421.47..427.34 |

Rest breakdown at start 0 / 1280: controllers 18.52/18.54, glue 10.10/9.76, norms 9.45/9.35,
routing 4.29/4.09, head 0.72/1.04.

## Unprofiled clean step (same probe, no Profile) [M]

Two runs each: start 0 = 330.28 and 335.49 ms (avg 332.88); start 1280 = 385.76 and 386.35 ms
(avg 386.06). Profile mode splits encoders at every barrier, so its stage sum overstates the real
step (e.g. 339.5 vs 332.9 ms at start 0; 407.1 vs 386.1 ms at full window).

## 512-token step price [E]

Wide-expert ordering test at T=512 grouped: experts 179.18 ms per 256 tokens vs 208.96 at T=256
[M], saving 29.78 ms per 256 tokens. Against clean 256-token steps that is 8.95% at start 0
(29.78/332.88) and 7.72% at full window (29.78/386.06); against the 402.5 ms figure in GOAL.md it is
7.4%. To reach 10% needs 33.29 ms saved at start 0 (3.5 ms more) or 38.61 ms at full window (8.8 ms
more). All large non-expert stages (dense, attention/cache, controllers, norms, glue) scale with
tokens; fixed-per-step non-expert work is only head ~0.7-1.0 ms, planner ~1.6 ms and barriers.
Halving those fixed costs cannot add 8.8 ms at full window. Decision: do NOT go for 512 under the
10% gate. (At start 0 only, counting unmeasured barrier savings could edge near 10%, but the
full-window long-prompt case stays below.)

Evidence: probes/results/clean/METAL-stage-{start0,start1280}-{a,b} and METAL-stage-clean-start{0,1280}-{a,b}.
