# Prompt attention: from waiting for reads to doing arithmetic

**Goal.** In a 256-token prompt step, attention and its cache take 15 ms at the start of a text and 91 ms once the window is full [M, ix-astra, one sample each]. Bring the 91 ms to 40 or less.

## Why it is slow

`attention_chunk` starts one threadgroup per token and key head. Each reads all keys and values of the window for itself. Three query heads share the read, the 256 tokens do not.

| For one 256-token step with a full window | |
|---|---:|
| Arithmetic | 164 GFLOP, 16 ms at 10.4 TFLOPS [E] |
| Keys and values requested | about 53 GB, mostly served by the chip cache [E] |
| Keys and values that differ | about 0.27 GB [E] |
| Time | 91 ms [M], so about 580 GB/s of requests [E] |

So the kernel waits for reads. The same window is read 256 times.

## Two steps

**A. Share the read, same bits.** One threadgroup handles 2 or 4 neighbouring tokens. It loads a key once and forms the scores of all of them, each with today's `simd_sum(dot(...))`. The same for values.
Each token keeps its own window start, its own 8 chains and its own order. Requests fall by 2 or 4.
Care: chain k of a token starts at its own first key. Tokens whose windows start at different keys meet the same key in different chains. So group tokens 8 apart, or carry the chain number along.
Limit: registers. 4 tokens x 3 heads = 12 queries of 4 floats per lane.

**B. Matrix units, a new order of additions.** Blocks of 8 queries x 8 keys, then 8 x 8 for the values. Requests fall by 8 or more and the matrix units do the work.
Matrix units add in one chain, today's score uses `simd_sum`. So the one-token kernel must move to the same new order. That changes bits once, everywhere, like the change that took prompts from 280 to 365 tokens per second.
Tie the chains to absolute positions, so they do not depend on where a token's window starts. A key outside the window gets weight 0, and adding 0 times a finite value changes nothing, except the sign of a zero.
It needs: the proof of the new order, a loss test, new recorded outputs, and a one-token kernel that is not slower.

## Order of work

1. A with 2 tokens, isolated, at position 1,280. Stop if it saves under 15%.
2. A with 4 tokens.
3. B only if A stays above 50 ms, because B touches the one-token path.

## What it is worth

| 256-token step, full window | ms |
|---|---:|
| Today | 531 [M] |
| Attention at 40 ms | 480 [E] |
| and the new expert kernels, if they save their 103 ms here too | about 377, 680 tokens per second [E] |

At 10.4 TFLOPS for everything, attention included, the step could reach 233 ms, or 1,100 tokens per second [E]. That is optimistic: it leaves out unpacking and softmax, and the matrix rate was measured on one kernel shape.
