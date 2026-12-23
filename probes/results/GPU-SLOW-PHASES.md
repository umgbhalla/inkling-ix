# The GPU is sometimes slower for a while

The same 300 tokens, same build, without a drafter, both runs marked clean [M]:

| Run | GPU time per token | Speed |
|---|---:|---:|
| First, right after a long check | 19.37 ms | 51.5 tokens/s |
| About 40 s later | 13.72 ms | 72.7 tokens/s |

- **Where the time went:** inside the GPU jobs. Time outside them was 0.04 ms per token in both runs [M]. The text was the same.
- **How often:** not often, but in phases. The 140 runs of the [speed series](../sample-dist/SPEED.md) show no such outlier in their totals [M]. Older probes saw old and new builds get slow together and then recover, for example [ENGINE-ATTRES-BCAST](ENGINE-ATTRES-BCAST.md) and [ENGINE-MICRO-REJECTS](ENGINE-MICRO-REJECTS.md) [M].
- **Not the drafter:** it happened with and without one.

**Cause: not proven.** The best guess is that the GPU lowers its clock, from heat or to save power [E]. The Mac was still warm shortly before the slow run. A run marked clean had little other CPU load, mains power and an idle GPU before and after it. The clock is not recorded.

**What would show it:** the same run twice after a minute of load and twice cool, with the GPU's clock state recorded beside it. That needs a private Apple interface, so it was left out.

**For your own timing:** wait until the Mac is cool, alternate the two builds, and repeat a slow result before you believe it.
