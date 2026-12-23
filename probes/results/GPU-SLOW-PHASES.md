# The GPU is sometimes slower for a while

The same 300 tokens, same build, without a drafter, both runs marked clean [M]:

| Run | GPU time per token | Speed |
|---|---:|---:|
| First, right after a long check | 19.37 ms | 51.5 tokens/s |
| About 40 s later | 13.72 ms | 72.7 tokens/s |

- **Where the time went:** inside the GPU jobs. Time outside them was 0.04 ms per token in both runs [M]. The text was the same.
- **How often:** not known. This pair was measured. Older probes also saw old and new builds get slow together and then recover, for example [ENGINE-ATTRES-BCAST](ENGINE-ATTRES-BCAST.md) and [ENGINE-MICRO-REJECTS](ENGINE-MICRO-REJECTS.md) [M].
- **Not the drafter:** it happened with and without one.

## The GPU clock drops

That pair was timed without watching the clock. A later series of [short runs](../categories/RESULTS.md) recorded it once per second. A normal run holds about 1,577 MHz. In 5 runs the clock was held down, and the steps took longer [M]:

| Run | Clock, MHz | GPU, °C | Tokens/s | ms per step |
|---|---:|---:|---:|---:|
| code-js-19-think | 926 to 988 | 58 to 60 | 78 | 34.3 |
| reasoning-104-direct | 485 to 774 | 55 to 59 | 61 | 52.0 |
| reasoning-109-think | 338 to 645 | 72 to 74 | 42 | 62.6 |
| tools-5-direct | 368 to 1193 | 72 to 85 | 36 | 63.3 |
| writing-84-think | 1257 to 1559 | 81 to 82 | 87 | 23.5 |

The harness had marked all 5 clean: little other CPU load and mains power.

**Why the clock drops is not proven.** Heat alone does not explain it: two of the runs were at only 55 to 60 °C, while the clock was full in 16 of 16 busy seconds at 90 °C or more. A limit on power is possible, since bursts drew up to 148 W, more than the adapter gives [E].

**For your own timing:** wait until the Mac is cool, alternate the two builds, and repeat a slow result before you believe it.
