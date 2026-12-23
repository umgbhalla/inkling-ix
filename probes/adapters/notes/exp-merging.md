# What survives when LoRA adapters are merged

Labels: [M] measured in this run on CPU, [S] source with URL, [E] estimate with the arithmetic.

## Short answer

1. The six adapters change nearly unrelated things. Cosine between any two whole changes is 0.024 to 0.056 [M]. A plain sum therefore keeps every parent at full strength (1.13 to 1.27) [M].
2. The cost is foreign change. In the six-way sum, each parent sits under 1.98 to 2.92 times its own size of other change [M]. In the opencode+pi sum it is 0.79 for opencode and 1.27 for pi [M].
3. The six adapters share almost the same A matrix. Median cosine between two adapters' A is 0.9992 to 0.9996 [M]. So the sum of all six is almost rank 32 already. Cutting it to rank 32 loses 0.13 percent of its energy, about 3.6 percent in size [M].
4. TIES style voting did not help. In the six-way case it keeps 0.33 to 0.51 of each parent, and in most cases it has a worse kept-to-foreign ratio than a plain sum [M]. The exceptions are small and favour the larger adapter.
5. The published Qwen super-adapter is exact concatenation with weight 1/2 for each parent. In all 90 sampled modules, every number matches bit for bit [M].

**What I would test first in real use:** opencode+pi as a plain sum cut to rank 32, at strengths 1/2 and 1. It has the size and running cost of one adapter. Whether it works better is not known from this experiment.

## How the numbers are defined

A parent change is W = 2 * B * A (alpha 64 / rank 32 = 2). M is the merged change. Totals run over 96 modules (24 layers, q/k/v/o).

- **kept** = how much of the parent is in the merge, measured along the parent. 1.00 is full strength. It can pass 1 because the other parents point slightly the same way.
- **foreign** = size of everything in the merge that is not along that parent, divided by the size of the parent.
- **cos** = direction match between merge and parent. It does not depend on the strength setting, so it is the fair number for comparing methods.

Scaling a merge by 1/2 halves kept and foreign together. Strength never buys a better ratio.

## All six adapters

Each cell is kept / foreign / cos [M].

| Method | pi | opencode | hermes | codex | omp | dsh |
|---|---|---|---|---|---|---|
| sum (cat, weight 1) | 1.27 / 2.92 / 0.40 | 1.13 / 2.23 / 0.45 | 1.18 / 2.36 / 0.45 | 1.14 / 1.98 / 0.50 | 1.18 / 2.27 / 0.46 | 1.18 / 2.84 / 0.38 |
| cat, weight 1/2 | 0.63 / 1.46 / 0.40 | 0.57 / 1.12 / 0.45 | 0.59 / 1.18 / 0.45 | 0.57 / 0.99 / 0.50 | 0.59 / 1.14 / 0.46 | 0.59 / 1.42 / 0.38 |
| mean (cat, weight 1/N) | 0.21 / 0.49 / 0.40 | 0.19 / 0.37 / 0.45 | 0.20 / 0.39 / 0.45 | 0.19 / 0.33 / 0.50 | 0.20 / 0.38 / 0.46 | 0.20 / 0.47 / 0.38 |
| sum / sqrt(N) | 0.52 / 1.19 / 0.40 | 0.46 / 0.91 / 0.45 | 0.48 / 0.96 / 0.45 | 0.47 / 0.81 / 0.50 | 0.48 / 0.93 / 0.46 | 0.48 / 1.16 / 0.38 |
| norm balanced per module, sum | 1.45 / 2.81 / 0.46 | 1.07 / 2.25 / 0.43 | 1.17 / 2.35 / 0.45 | 1.00 / 2.04 / 0.44 | 1.14 / 2.27 / 0.45 | 1.33 / 2.76 / 0.43 |
| norm balanced per adapter, sum | 1.45 / 2.81 / 0.46 | 1.07 / 2.25 / 0.43 | 1.17 / 2.35 / 0.45 | 1.00 / 2.04 / 0.44 | 1.14 / 2.28 / 0.45 | 1.33 / 2.76 / 0.44 |
| sum, SVD to rank 32 | 1.27 / 2.91 / 0.40 | 1.13 / 2.23 / 0.45 | 1.18 / 2.36 / 0.45 | 1.14 / 1.98 / 0.50 | 1.17 / 2.27 / 0.46 | 1.18 / 2.84 / 0.38 |
| sum, SVD to rank 64 | 1.27 / 2.92 / 0.40 | 1.13 / 2.23 / 0.45 | 1.18 / 2.36 / 0.45 | 1.14 / 1.98 / 0.50 | 1.18 / 2.27 / 0.46 | 1.18 / 2.84 / 0.38 |
| sum, SVD to rank 96 | 1.27 / 2.92 / 0.40 | 1.13 / 2.23 / 0.45 | 1.18 / 2.36 / 0.45 | 1.14 / 1.98 / 0.50 | 1.18 / 2.27 / 0.46 | 1.18 / 2.84 / 0.38 |
| norm balanced per module, sum, SVD to rank 32 | 1.45 / 2.81 / 0.46 | 1.07 / 2.25 / 0.43 | 1.17 / 2.34 / 0.45 | 1.00 / 2.04 / 0.44 | 1.13 / 2.27 / 0.45 | 1.33 / 2.75 / 0.43 |
| norm balanced per module, sum, SVD to rank 64 | 1.45 / 2.81 / 0.46 | 1.07 / 2.25 / 0.43 | 1.17 / 2.35 / 0.45 | 1.00 / 2.04 / 0.44 | 1.14 / 2.27 / 0.45 | 1.33 / 2.76 / 0.43 |
| norm balanced per module, sum, SVD to rank 96 | 1.45 / 2.81 / 0.46 | 1.07 / 2.25 / 0.43 | 1.17 / 2.35 / 0.45 | 1.00 / 2.04 / 0.44 | 1.14 / 2.27 / 0.45 | 1.33 / 2.76 / 0.43 |
| one shared A: 2*(B1+..+BN)*mean(A), rank 32 | 1.26 / 2.91 / 0.40 | 1.13 / 2.23 / 0.45 | 1.18 / 2.35 / 0.45 | 1.14 / 1.97 / 0.50 | 1.17 / 2.27 / 0.46 | 1.18 / 2.83 / 0.39 |
| mean of factors A and B | 0.21 / 0.48 / 0.40 | 0.19 / 0.37 / 0.45 | 0.20 / 0.39 / 0.45 | 0.19 / 0.33 / 0.50 | 0.19 / 0.38 / 0.46 | 0.20 / 0.47 / 0.39 |
| TIES density 0.2 | 0.45 / 1.79 / 0.24 | 0.48 / 1.37 / 0.33 | 0.48 / 1.45 / 0.32 | 0.51 / 1.22 / 0.39 | 0.49 / 1.40 / 0.33 | 0.43 / 1.73 / 0.24 |
| TIES density 0.2, SVD to rank 32 | 0.44 / 1.33 / 0.32 | 0.48 / 1.00 / 0.44 | 0.48 / 1.06 / 0.41 | 0.51 / 0.87 / 0.51 | 0.48 / 1.02 / 0.43 | 0.43 / 1.29 / 0.31 |
| TIES density 0.2, SVD to rank 96 | 0.45 / 1.41 / 0.30 | 0.48 / 1.06 / 0.42 | 0.48 / 1.13 / 0.39 | 0.51 / 0.93 / 0.48 | 0.49 / 1.09 / 0.41 | 0.43 / 1.37 / 0.30 |
| TIES density 0.5 | 0.44 / 1.57 / 0.27 | 0.47 / 1.20 / 0.37 | 0.47 / 1.27 / 0.35 | 0.50 / 1.06 / 0.42 | 0.47 / 1.22 / 0.36 | 0.43 / 1.52 / 0.27 |
| TIES density 1.0 | 0.35 / 1.11 / 0.30 | 0.35 / 0.85 / 0.38 | 0.36 / 0.90 / 0.37 | 0.37 / 0.75 / 0.44 | 0.36 / 0.87 / 0.38 | 0.33 / 1.08 / 0.30 |
| TIES density 1.0, SVD to rank 32 | 0.35 / 0.93 / 0.35 | 0.35 / 0.70 / 0.45 | 0.36 / 0.75 / 0.43 | 0.37 / 0.61 / 0.51 | 0.35 / 0.72 / 0.44 | 0.33 / 0.91 / 0.34 |
| TIES density 1.0, SVD to rank 96 | 0.35 / 0.96 / 0.34 | 0.35 / 0.73 / 0.44 | 0.36 / 0.77 / 0.42 | 0.37 / 0.64 / 0.50 | 0.36 / 0.74 / 0.43 | 0.33 / 0.93 / 0.34 |
| TIES density 0.2 on factors A and B | 0.24 / 1.33 / 0.17 | 0.26 / 1.03 / 0.24 | 0.26 / 1.09 / 0.23 | 0.27 / 0.93 / 0.28 | 0.26 / 1.06 / 0.24 | 0.23 / 1.29 / 0.18 |

## The pair opencode + pi

Each cell is kept / foreign / cos [M]. For two parents, weight 1/2 and the mean are the same thing. The full sum has rank 64 at most, so cuts to 64 and 96 change nothing and are left out for it.

| Method | opencode | pi |
|---|---|---|
| sum (cat, weight 1) | 1.02 / 0.79 / 0.79 | 1.04 / 1.27 / 0.63 |
| cat, weight 1/2 | 0.51 / 0.39 / 0.79 | 0.52 / 0.63 / 0.63 |
| mean (cat, weight 1/N) | 0.51 / 0.39 / 0.79 | 0.52 / 0.63 / 0.63 |
| sum / sqrt(N) | 0.72 / 0.56 / 0.79 | 0.73 / 0.90 / 0.63 |
| norm balanced per module, sum | 0.92 / 0.89 / 0.72 | 1.17 / 1.13 / 0.72 |
| norm balanced per adapter, sum | 0.92 / 0.89 / 0.72 | 1.17 / 1.13 / 0.72 |
| sum, SVD to rank 32 | 1.02 / 0.79 / 0.79 | 1.03 / 1.27 / 0.63 |
| norm balanced per module, sum, SVD to rank 32 | 0.92 / 0.89 / 0.72 | 1.17 / 1.13 / 0.72 |
| one shared A: 2*(B1+..+BN)*mean(A), rank 32 | 1.02 / 0.79 / 0.79 | 1.03 / 1.27 / 0.63 |
| mean of factors A and B | 0.51 / 0.39 / 0.79 | 0.52 / 0.63 / 0.63 |
| TIES density 0.2 | 0.64 / 0.75 / 0.65 | 0.58 / 1.11 / 0.46 |
| TIES density 0.2, SVD to rank 32 | 0.64 / 0.52 / 0.78 | 0.58 / 0.87 / 0.55 |
| TIES density 0.2, SVD to rank 96 | 0.64 / 0.56 / 0.75 | 0.58 / 0.92 / 0.54 |
| TIES density 0.5 | 0.80 / 0.73 / 0.74 | 0.68 / 1.20 / 0.49 |
| TIES density 1.0 | 0.73 / 0.68 / 0.73 | 0.59 / 1.12 / 0.47 |
| TIES density 1.0, SVD to rank 32 | 0.72 / 0.49 / 0.83 | 0.59 / 0.94 / 0.53 |
| TIES density 1.0, SVD to rank 96 | 0.73 / 0.53 / 0.81 | 0.59 / 0.98 / 0.51 |
| TIES density 0.2 on factors A and B | 0.32 / 0.61 / 0.46 | 0.29 / 0.83 / 0.33 |

## What each method does

- **Plain sum and exact concatenation are the same merge.** The largest relative difference in the modules checked was 2.7e-07, which is float32 rounding [M]. Concatenation only stores it as rank 64 or 192.
- **Mean** keeps 0.19 to 0.21 of each of six parents, and 0.51 to 0.52 for the pair [M].
- **SVD cut.** Energy of the six-way sum lost beyond rank 32 / 64 / 96: 0.13 / 0.006 / 0.002 percent [M]. For the pair beyond rank 32: 0.064 percent [M]. The worst single module loses 0.44 percent at rank 32 [M]. Rank 16 would lose 16.5 percent (six) and 17.7 percent (pair) [M], so 32 is the natural stopping point.
- **Norm balancing** evens out unequal parents. Adapter sizes run from 0.645 (pi) to 0.897 (codex) [M]. For the pair it moves cos from 0.79 / 0.63 to 0.72 / 0.72 [M]: pi gains what opencode loses. One factor per adapter gives nearly the same result as one factor per module.
- **TIES** on the full change (largest 20 percent of entries kept per tensor) keeps 0.43 to 0.51 in the six-way case, with cos 0.24 to 0.39 against 0.38 to 0.50 for the sum [M]. Its result is also not low rank. Cutting it to rank 32 improves cos, mostly by removing spread-out noise that the voting added.
- **TIES on A and B separately** is worse still: cos 0.17 to 0.28 for six [M].
- **TIES exceptions.** Voting with no trimming plus a rank 32 cut gives opencode cos 0.83 in the pair (sum: 0.79), but pi drops to 0.53 (sum: 0.63) [M]. In the six-way case codex gains about 0.01 and all others lose [M].

## Why rank 32 is enough: one shared A

- Between any two adapters the lowest single-module cosine of A is 0.9968 [M]. The row spaces overlap by at least 99.6 percent; two unrelated ones would overlap by about 1 percent (32 / 2304 = 1.4 percent, 32 / 3072 = 1.0 percent) [E].
- The B matrices are nearly unrelated: median cosine 0.005 to 0.026 [M].
- A still looks like the usual random start: flat distribution (kurtosis 1.80, a uniform one has 1.8), largest entry about 1.03 to 1.05 times 1/sqrt(input size) [M]. The likely reason is the same random seed in every run, with A moving very little: two adapters' A differ by a median of 2.9 to 4.0 percent in size [M]. The seed is my inference; I did not find it stated.
- So 2 * (B1 + ... + BN) * mean(A) is a rank 32 merge with no SVD. Its energy error against the exact sum is 0.20 percent for six and 0.11 percent for the pair, about 4.5 and 3.2 percent in size [M].
- Averaging A and B separately is normally wrong. Here it lands almost on the true mean, only because A is shared. Do not rely on this for adapters from another source.
- **The catch:** all six adapters read the same 32 input directions in each module. No parent has an input space of its own, so the parents are not separated by what they read. For inputs a parent reads, the error is as large as the total foreign change (own_err in the summary CSV).

For the engine: a rank 32 merge is about 53 MB and costs the same per token as one adapter. The exact six-way form is rank 192, about 318 MB (6 * 53) with 6 times the adapter arithmetic [E]. Neither was run in the engine.

## Ground truth: the published Qwen3.8-27B merge

The four files total 3.8 GB, not 1.3 GB. I read every third layer by byte range: 22 of 64 layers, 90 of 256 modules, 1.33 GB [M]. The downloaded weights are deleted. The files were pinned to fixed revisions, listed in the script.

| Test | Result [M] |
|---|---|
| Order of the three rank 32 blocks | pi, hermes, opencode in all 90 modules |
| A of the merge | bit-identical copy of each parent's A |
| B of the merge | bit-identical to 0.5 times each parent's B |
| Blind fit using only the final products | 0.5, 0.5, 0.5; leftover at most 6.0e-15 |

Relative error of each candidate formula against the published merge [M]:

| Candidate | min | median | max |
|---|---|---|---|
| Concatenation, weight 1/2 | 1.9e-15 | 4.8e-15 | 6.0e-15 |
| Same, SVD cut to rank 64 | 0.0001 | 0.010 | 0.027 |
| Same, SVD cut to rank 32 | 0.012 | 0.050 | 0.080 |
| Mean (weight 1/3) | 0.333 | 0.333 | 0.333 |
| Norm balanced mean | 0.333 | 0.334 | 0.339 |
| Mean of A and B factors | 0.334 | 0.337 | 0.359 |
| Plain sum (weight 1) | 1.000 | 1.000 | 1.000 |

This agrees with the model card, which states concatenation at weight 1/2 and rank 96 [S: https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter]. I had read the card before running the test, so this confirms a claim rather than being a blind discovery. The card also says weights 1/3, 1/2 and 1 were compared on Terminal-Bench 2.1 with earlier adapters, and 1/2 gave the best balance [S: same card]. That is their result on another model; the best strength for Inkling is open.

The Qwen parents behave the same way: a rank 32 cut stays within 5 percent at the median, so they seem to share a starting A too.

## Limits

- **Closeness in weights is not quality in use.** No text was generated and no task was run. A merge with cos 0.45 may work well or badly. Foreign change may be harmful, harmless or useful.
- All entries count equally here. Real inputs do not hit all 32 directions equally, and q/k/v/o do not matter equally.
- The main totals count each layer once. The middle 12 layers run three times. Counting them three times moved kept by at most 0.04 and cos by at most 0.012 for the sum and for TIES at 20 percent [M]. How errors build up through the loop was not tested.
- Totals hide spread. In the six-way sum pi's kept value runs from 0.91 to 2.60 by module, median 1.08 [M].
- Fitting the merge into the quantized base weights was not tested here. Rounding may remove part of a small change.
- TIES was run per tensor with my own code, at three trim levels only. The SVD cuts of TIES use a randomized method, so they are approximate.
- The other 42 Qwen layers were not checked.

## Files

- /path/to/adapters/out/exp-merging.py : all methods, structure and summary
- /path/to/adapters/out/exp-merging-groundtruth.py : ranged download and formula test
- /path/to/adapters/out/exp-merging-summary.csv : one row per set, method and parent
- /path/to/adapters/out/exp-merging-modules.csv : the same by layer and module
- /path/to/adapters/out/exp-merging-structure.csv : cosines, norms and rank losses
- /path/to/adapters/out/exp-merging-groundtruth.csv : 90 Qwen modules
