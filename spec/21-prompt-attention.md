# Prompt attention: from waiting for reads to doing arithmetic

**Goal.** In a 256-token prompt step, attention and its cache take 15 ms at the start of a text and 91 ms once the window is full [M, ix-astra, one sample each]. Bring the 91 ms to 40 or less.

## FlashAttention, taken apart for this machine

| Its idea | Made for | Here |
|---|---|---|
| Cut keys and values into tiles that fit in fast memory | GPUs with small, fast on-chip memory | The window of one key head is 0.5 MB and fits in the chip cache already. The scarce thing is reads from that cache into registers |
| One pass: rescale the softmax when a larger score appears | not storing all scores | We walk the keys twice and store the scores. One pass saves the second walk and a barrier, but rounds differently |
| Many queries per tile | matrix units | **Missing here.** Each token walks alone |
| Known mask shapes | skipping empty tiles | We only visit keys inside the window |

What this model adds: three query heads share a key head, distances up to 1,023 have a learned bias, and a sink scales the result.

### Formulas we may change

Proved in [Attention.lean](../lean/spec/IxSpec/Attention.lean), about 11 s to check:

| Theorem | Says | Allows |
|---|---|---|
| `shared_reads` | Tokens that walk the keys together, each taking only its own, end exactly where they end alone. For **any** step, rounding included | step A, same bits |
| `same_chain` | Tokens whose windows start 8 apart have the same 8 chains | which tokens to group |
| `end_state` | One pass with rescaling gives softmax attention with the sink, in real numbers | one pass instead of two |
| `any_order` | Tiles may come in any order, in real numbers | matrix units, step B |
| `sink_is_a_key` | The sink is one more key with value 0. A division, a logarithm and a sigmoid become one division, in real numbers | a cheaper ending |

The last three change rounding. They need a loss test before use.

Lean does not see the Metal code. That link is the [checker](../checker/README.md): it compares the compiled kernels, formula by formula, for the cases it runs.

## Why it is slow

`attention_chunk` starts one threadgroup per token and key head. Each reads all keys and values of the window for itself. Three query heads share the read, the 256 tokens do not.

| For one 256-token step with a full window | |
|---|---:|
| Arithmetic | 164 GFLOP, 16 ms at 10.4 TFLOPS [E] |
| Keys and values requested | about 53 GB, mostly served by the chip cache [E] |
| Keys and values that differ | about 0.27 GB [E] |
| Time | 91 ms [M], so about 580 GB/s of requests [E] |

**Our first guess was that the kernel waits for reads,** because the same window is read 256 times. Step A was built to test it, and it was slower:

| Position 1,280, 16 pairs, both orders [M, ix-astra] | Local | Global |
|---|---:|---:|
| 2 tokens share a read | +31.6% | +23.2% |
| 4 tokens share a read | +144.7% | +145.6% |

Slower at positions 0, 768 and 1,024 too. All output bytes matched.

Then [narrow.metal](../probes/attention-share/narrow.metal): the same instructions, but only 16 KB of keys per head. It took 1,599 us against 1,571 us, +1.7% over 20 pairs [M, ix-astra]. **So reads from far caches do not explain the time of a local visit.** Reads from the nearest memory, barriers and instruction rate are not separated yet.

**Second guess [E]:** the time goes into instructions around the arithmetic. One step has 321 million query and key pairs. At 91 ms that is roughly 70 SIMD instructions per pair, if the GPU issues 4 per core and cycle. The dot product and the weighted sum need 8. The rest would be the sum across lanes, the exponential, conversions, loads and stores.

## Two steps

Step A is written: [shared.metal](../probes/attention-share/shared.metal), with 2 or 4 tokens per group, and its [check](../probes/attention-share/check.py). **Stopped:** slower, see above.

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

A failed its stop test at 2 and at 4 tokens. `narrow.metal` ruled out far reads. B was then built and **stopped**: about 4 times faster on prompt chunks alone, but its one-token form was slower, 61.6 against 69.1 tok/s [M]. See the [results](../probes/attention-lab/RESULTS.md).

## What it is worth

| 256-token step, full window | ms |
|---|---:|
| Today | 531 [M] |
| Attention at 40 ms | 480 [E] |
| and the new expert kernels, if they save their 103 ms here too | about 377, 680 tokens per second [E] |

At 10.4 TFLOPS for everything, attention included, the step could reach 233 ms, or 1,100 tokens per second [E]. That is optimistic: it leaves out unpacking and softmax, and the matrix rate was measured on one kernel shape.
