# First-miss alternatives on Instruct

Run `python3 -B probes/megakernel/ix-astra/tree/ceiling.py` from the repo root. The Red Hat archive in `../inkling-ix-perf/drafters/narrow/model/hits.json` contains 1995 recorded anchors [M]. It records the length of the exact prefix and confidence values, with no alternative token IDs. The category totals alone cannot distinguish a missed round from later guesses thrown away after that miss.

Use the same confidence policy, price table and scalar tail as `probes/narrow/bound.py`. An optimistic oracle knows the first wrong slot and buys enough siblings to include the true token. Its child supplies one extra target token. It never treats the old continuation as valid after divergence. Every hop re-evaluates confidence on the recorded history at the new cursor.

The reference costs include the original anchor and main line. Incremental verification uses the Instruct curve through width 8 [S], then slopes of 2.25 and 3.60 ms per extra node [E]. This is a sensitivity range, without measured tree prices. The assumed draft cost is 2.45 ms [S]. Private deltas use 196608 bytes of KV and 1277952 bytes of convolution history per node [S]. Charge an extra read and write at 510 GB/s, or 5.78 us per node [E]. The original line's prefix is shared. Separate overlays must preserve the correct ancestors and promote only accepted state. Full prefix cloning, masks, coordination, additional feature movement and host overhead would cost more.

The line takes 638 rounds with 569 nonempty proposals and 330 first misses [E]. The first misses by slot are 135, 88, 48, 23, 15, 11 and 10 [E]. All gains below are counterfactual [E] for one extra leaf at the true first miss. The optional oracle can also decline an unhelpful fork with knowledge of future rounds.

| Assumed correct rank | Always branch, pooled | Always branch, code | Optional oracle, pooled |
|---|---|---|---|
| 2 | +13.42 to +14.02% | +6.44 to +7.01% | +17.13 to +17.38% |
| 3 | +8.37 to +9.52% | +2.60 to +3.81% | +14.18 to +14.62% |
| 4 | +3.61 to +5.42% | -1.25 to +0.79% | +11.67 to +12.31% |

## Recorder

Build with `bash probes/megakernel/ix-astra/tree/build.sh`. This compiles private copies of the drafter pick and host. It preserves the stock greedy winner, exposes the final 16 selector candidates [S], and records the leading 4 [S] with probability derived from their original score difference. These are ranked only within the selector shortlist and conditioned on the winning predecessor. Each first miss therefore has the right parent. No deeper alternate subtree is claimed.

The GPU coordinator can run the following pilot, then repeat with different greedy recordings. The host precomputes causal target features inside the feature ring, rewinds the draft cursor and visits every anchor in order. It stops before the GPU budget. Replay rejects incomplete recordings.

```sh
probes/harness/ixprobe MK-tree-coding-122-think --repeat 1 --timeout 60 --lease gpu,mem -- probes/megakernel/ix-astra/tree/build/record ../inkling-ix-perf/categories-20261223/raw/coding-122-think.json 96
python3 -B probes/megakernel/ix-astra/tree/replay.py probes/results/clean/MK-tree-*/run-1.out
```

Before inspecting the pilot, the non-oracle comparison is a single sibling at the slot maximizing the product of prefix and runner-up probabilities, only when that product reaches 0.20 [S]. It pays for that node on misses and hits alike. The oracle instead sees the correct rank and future cost. Both compare against the same single line.

## Reject the single-sibling tree

All 4 runs were clean, each with 96 anchors [M]. Count the first mismatch against the recorded greedy continuation on each anchor, before the drafter changes predecessor. These overlapping windows are not independent samples. Columns give the rank of the correct token on a first mismatch [M]. Absent means outside the recorded choices.

| Recording | Rank 2 | Rank 3 | Rank 4 | Absent | All slots correct |
|---|---|---|---|---|---|
| coding-122-think | 20 | 3 | 0 | 6 | 67 |
| math_reasoning-425-think | 13 | 2 | 2 | 3 | 76 |
| qa-327-think | 35 | 11 | 4 | 14 | 32 |
| writing-81-think | 28 | 15 | 2 | 17 | 34 |
| Total | 96 | 31 | 8 | 40 | 209 |

The runner-up fixed 96 of 175 first misses [M]. Under the confidence policy, 28 extra leaves yielded a modeled +3.41 to +3.95% [E] including node and cache charges. With access to the correct slot, rank and future costs, an oracle bought 11 forks and gained +9.59 to +9.81% [E]. The practical policy falls below the 5% noise threshold [S]. These are CPU replay results on short excerpts. No branched target kernel ran. No throughput estimate extends to all categories.
