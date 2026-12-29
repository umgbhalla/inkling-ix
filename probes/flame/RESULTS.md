# Where the time goes after the speed work

Final flame graphs of three steps, Instruct, M4 Max. [M] measured, [S] from the source, [E] estimated.

| Step | Time [M] | Floor by bytes [E] | Over the floor | Flame graph | Table |
|---|---:|---:|---:|---|---|
| One token, position 57 | 12.71 ms | 8.71 ms | 4.00 ms | [svg](out/final-plain.svg) | [txt](out/final-plain.txt) |
| Check of 4, position 1,160 | 23.88 ms | 15.51 ms | 8.36 ms | [svg](out/final-check4.svg) | [txt](out/final-check4.txt) |
| Check of 8, position 1,160 | 34.55 ms | 22.86 ms | 11.69 ms | [svg](out/final-check8.svg) | [txt](out/final-check8.txt) |

The floor is all bytes a step reads and writes at 510 GB/s. Real kernels cannot reach it everywhere, because some also need arithmetic.

**Compare only runs from the same burst.** The GPU was slower as a whole in the evening than in the afternoon. The first graph of a check of 8 shows 33.50 ms at position 1,150, taken in the afternoon.
In the evening, back to back on that step, the afternoon build of this tool took 35.6 and 36.0 ms (and 102.7 in its first, cold run) and the final build 33.8, 33.8 and 34.0 [M].

## What is left

One token, 4.0 ms over the floor [M]:

- The big weight reads run at 80 to 99% of 510 GB/s. The experts still lose 0.74 ms, the joined output projection 0.20.
- About 2 ms sit in small stages that move almost no bytes: rounding the expert inputs 0.57, block mixing norms 0.38, the router 0.28.
- 0.99 ms belongs to no single kernel. Barriers and starts of stages are in it.

Check of 8, 11.7 ms over the floor [M]:

- Attention over the local window 2.57 ms, over the whole text 0.58.
- Experts used by 3 or 4 tokens 1.58 ms. Those used by 1 or 2 tokens run at the limit.
- The matrix screen of the output head 0.81 ms: arithmetic, not memory.
- 3.56 ms belongs to no single kernel.

## What was tried

Kept and lost ideas with their numbers: [EXPERIMENTS.md](../../docs/EXPERIMENTS.md), rows 23 to 32 and the list below them. All attempts as data: [climb.jsonl](../results/climb.jsonl).

End to end against the build before this work (`14f6b62`), 4 code prompts, 128 tokens, same tokens [M]: plain 73.5 → 76.2 tokens/s, with the drafter 149.6 → 156.8. Single runs with other programs on the CPU. An earlier test the same day gave 75.8 and 158.3, so the last digits are noise.
Reading 10,000 prompt tokens: 17.2 → 12.0 s of GPU time, two runs of the final build [M]. The flame graphs above were taken before the last changes (rows 31 to 33), which save at most 0.5 ms in a check of 4 or 8 tokens. The byte ledger describes the engine up to row 32: it does not know the table of layer 0.
Over [24 kinds of text](../results/DAY-24-KINDS.md) with the drafter: 129.8 → 139.5 tokens/s, 7.5% per prompt on average.

## How it was measured

`cut/final.sh` leaves one kind of kernel out of the real step and measures what the step gains, in both orders, two repeats. [How the measured step differs from the real one](cut/README.md).
Most runs had other programs on the CPU (`CPU_LOAD=ok`). The full step without anything left out varied by 1.2% over 32 runs of the check of 8.
