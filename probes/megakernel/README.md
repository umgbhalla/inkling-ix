# Megakernel experiments

Question: can fewer, larger or better overlapped GPU kernels make Inkling-2-Mini faster on this M4 Max, with the same bits?

What others did, with sources: [docs/research/megakernels.md](../../docs/research/megakernels.md).
Runs are in `probes/results/clean/MK-*`. Limits were set before each test.

| Idea | Result [M] | Verdict |
|---|---|---|
| [Gate projection beside attention](ix-astra/README.md) | 13.64 → 13.20 ms per token on short text (6 pairs), 16.38 → 16.01 at 1,168 tokens (4 pairs), same bits | in the engine |
| [Attention split over 96 groups](ix-astra/chains/README.md) | 6 to 25 µs slower per layer visit | dropped |
| [SwiGLU inside the expert kernel](ix-astra/swiglu/README.md) | about 0.05 ms per token [E] | dropped |
| [Residual mixing in 3 groups](ix-metal/README.md) | 1.02 to 1.11 times faster, needed 1.3 | dropped |
| [Rounding with all reads first](ix-metal/README.md) | 0.03 µs saved, or 39% slower | dropped |
| [One pipeline for several small kernels](ix-metal/README.md) | changing pipelines costs nothing extra, the combined one is slower | dropped |
| [Residual mixing fused with a norm](ix-astra/pairnorm/README.md) | not run | open |
| One kernel that stays alive for many stages | not run, being built with hard limits on every wait | open |

The runs of the first row had other programs on the CPU (marked clean=0). A separate clean run agrees at full GPU clock, but some of its runs were slowed by a lower clock.

## The step that matters with a drafter

The gate change only speeds up steps of one token. With the drafter, most steps check several. Profile of such steps (`MK-check-profile`, stage sums, ms):

| | 4 tokens, start of text | 8 tokens, start of text | 4 tokens, after about 1,150 | 8 tokens, after about 1,150 |
|---|---:|---:|---:|---:|
| Experts | 9.95 | 18.76 | 9.61 | 17.79 |
| Attention projections, with the gate | 4.30 | 4.29 | 4.41 | 4.31 |
| Output projection | 1.88 | 1.94 | 1.86 | 1.89 |
| Attention | 0.68 | 0.76 | 4.34 | 4.40 |
| Storing keys and values, and preparing queries | 0.36 | 0.41 | 2.10 | 2.18 |
| All other stages | 4.84 | 5.28 | 4.88 | 5.28 |

The late columns are from `MK-check-profile-late`, made with a profiler that waits for a late step.
The experts are the largest part. But attention and its preparation grow from about 1 to 6.5 ms once the 1,024-token window is full, and cost the same for 4 tokens as for 8. So they are not limited by memory: that is the next target.

Three changes for these steps passed on their own, all with the same bits. None is in the engine yet, and no gain in tokens/s is shown yet:

| Change | Saved per check [M] | Runs |
|---|---|---|
| Six attention matrices repacked for steps of several tokens | 1.0 to 1.8 ms, needs about 1 GB more memory [E] | `MK-astra-lanes`, 2 clean |
| Bias table with 512 threads per head instead of 128 | 1.2 to 1.4 ms, stage times, window full | `MK-query-threads`, CPU busy |
| Attention with one head per group | 0.6 ms at 4 tokens, but 0.16 ms slower at 8 | `MK-astra-chunk`, 2 clean |

A first test of the bias change on a whole prompt (`MK-query-fixed`) and with the drafter (`MK-query-drafter`) showed no clear difference: the clock and the number of guesses varied more than the expected gain.
