# Where the time of one step goes

A step is one GPU program of 1,382 kernel calls (one token) or 3,663 (a check of 8 tokens). This folder measures what each kind of call costs, what its bytes would cost at the memory limit of 510 GB/s, and what changes made it faster.

[M] measured, [S] from the source, [E] estimated. All on the M4 Max, Instruct weights.

**Final graphs and what is left: [RESULTS.md](RESULTS.md).** The costs below are the first ones.

| Folder | What it does |
|---|---|
| [cut](cut/) | Runs the real step with one kind of kernel left out, or with a changed kernel against today's, in both orders, and compares all bytes. `flame.py` joins the costs with the bytes |
| [bytes](bytes/README.md) | Counts the bytes every kernel call reads and writes |
| [gaps](gaps/README.md) | GPU idle time between steps, plain and with the drafter |
| [attention](attention/) | Attention kernels with more threads per group, for 2 to 8 tokens |
| [astra](astra/README.md) | Folded norms, one-token attention with 32 SIMD groups, expert variants, expert plan |
| [light](light/README.md) | The small stages between the big reads |
| [mtl4](mtl4/) | What a barrier costs, Metal 3 against Metal 4 |
| [DESIGNS.md](DESIGNS.md) | All ideas with their stop limits and reviews |

## Costs

Leaving a kernel out shows what the step gains without it [M]. A cost under its floor means the kernel shares its stage with others. Tables and graphs: [out](out/), flame graphs as SVG. They were taken before the attention change in row 23 of the [experiments](../../docs/EXPERIMENTS.md).

| Step | Time [M] | Floor by bytes [E] | Largest losses against the floor |
|---|---:|---:|---|
| One token, position 57 | 13.03 ms | 8.72 ms | experts 0.67, small stages of the controllers and block mixing about 2.2, shared 1.11 |
| Check of 4, position 1,160 | 25.4 ms | 15.96 ms | attention 3.73, now cut by 2.2 |
| Check of 8, position 1,160 | 33.5 ms | 22.73 ms | attention 3.69. The two NVFP4 expert kernels that do the work together run at 91% of the limit |

`plan_experts` shows 1.18 ms in the check of 8. That is not its own time: without it the experts run with an old plan. Measured alone it takes 5 to 8 µs per visit.

## Idle time

222 pairs of rounds, 9 clean runs, tokens equal to plain writing [M].

| Gap | Median | What follows |
|---|---:|---|
| Plain token to token | 0.0008 ms | nothing left |
| End of a check to the next draft | 0.29 ms | about 1% of a round, open |
| End of a draft to its check, step encoded ahead | 0.30 ms | |
| The same, step not encoded ahead (19% of rounds) | 1.67 ms | encoding all counts would save 0.25 ms per round, limit was 0.30: dropped |
| First step of a width in a new process | 8 to 11 ms | once per process |
