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

| | 4 tokens | 8 tokens |
|---|---:|---:|
| Experts | 9.95 | 18.76 |
| Attention projections, with the gate | 4.30 | 4.29 |
| Output projection | 1.88 | 1.94 |
| Attention | 0.68 | 0.76 |
| All other stages | 5.20 | 5.69 |

So for guessed text the experts are the target. Attention, with its sliding window, is about 3% at this length (1,168 tokens).
