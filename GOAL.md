# Goal

**Turn every step that waits for memory into a step that is limited by arithmetic, then reach that limit. Prove that the model stays the same.**

This is a proposal for the team. Challenge it on trochia. Labels: [M] measured, [S] source, [E] estimated or computed.

**Order, set by the user:** first get everything out of the **original weights**, with kernels that know this model's own formats (NVFP4, MXFP8, BF16) and its structure (loops, 128 experts, shared inputs).
Guessing, extra units and any cut-down weights come after that.

## Rules that never bend

1. **Same maths.** A change keeps the bits, or it brings a Lean proof and a loss test that shows no measurable loss.
2. **Only kept tokens count.** A busy GPU that works on wrong guesses is not progress. We report kept tokens per second, and busy time next to it.
3. **The Mac stays healthy.** Heavy use comes in short bursts, then rest and cleanup. `scripts/budget.sh` decides.

## Where we stand

**Update, 2026-12-22:** the step times below are from before the 32-row expert kernel and the 12-bit weights. The engine now writes 73 tok/s and reads a 1,208-token prompt at 636 tok/s [M].

In the time the memory delivers 1 byte, the matrix units can do about 31 operations [E]. A step gives them far fewer:

| Tokens in a step | Operations per byte [E] | Limited by | Memory time, in one-token steps [E] |
|---:|---:|---|---:|
| 1 | 1.7 | memory | 1 |
| 8 | 4.5 | memory | 3.1 |
| 32 | 9.5 | memory | 5.8 |
| 100 | 27 | memory, just | 6.5 |
| about 110 | 31 | both | 6.5 |
| 256 | 68 | arithmetic | 6.5, but arithmetic takes 14.5 |

This assumes that tokens pick experts at random. Real neighbours share more, so real steps read less.

**The key fact:** beyond about 32 tokens a step reads almost all experts anyway. More tokens are then nearly free for the memory.
So 100 tokens cost the memory 6.5 times one token, not 100 times.

**Today we are far from that.** A 256-token prompt step takes 466 ms, and a one-token step about 14.5 ms [M]. That is 32 times, where 14.5 would be possible [E].

| Stage | 256 tokens now [M] | Floor [E] | 1 token now [M] | Floor [E] |
|---|---:|---:|---:|---:|
| Experts | 330 ms | 100 | 4.4 ms | 3.6 |
| Dense matrices | 73 | 42 | 5.5 | 5.1 |
| Output head | 0.7 | | 0.7 | 0.6 |
| Everything else | 57 | | 4.9 | about 0.3 |

Stage times come from ix-astra's split runs, which add gaps between stages. The gaps are left out here.
The one-token stages add up to about 15.5 ms, more than the 14.5 ms of a normal run, because splitting costs time. The one-token runs follow a 128-token text. Longer texts add cache reads: about 0.4 ms at 1,024 tokens [E].

- **Prompts:** the experts are the problem. They take 71% of the step and 3.3 times their arithmetic.
- **One token:** the matrices are already close to memory speed. The small kernels are the problem: about 5 ms for few bytes: attention memory and loop controllers.

## What others reach on the same Mac

M4 Max, 40 GPU cores. All of these run the Instruct model, we run Base. The network is the same.

| | Weights | Writing, no guesses | Prompts |
|---|---|---:|---:|
| llama.cpp | nearly full precision | 37 tok/s [S] | 593 [S] |
| [TrevorS fork](https://github.com/TrevorS/llama.cpp-inkling2) | nearly full precision | 47.6 [S] | 900 [S] |
| **ours** | **as published, exact** | **73** [M] | **636** [M] (1,208 tokens) |
| [oMLX, 4-bit file](https://omlx.ai/benchmarks/performance/j7x18iyo) | cut to 4 and 8 bits | 85 at 1k [S] | 1,071 at 8k [S] |

- **Writing: they read fewer bytes.** A mixed 4 and 8 bit file like oQ4e needs about 3.7 GB per token, ours 4.9 [E]. If the 85 tok/s file is alike, both engines use 60 to 66% of what memory allows [E].
- **Prompts: we are slower, and bytes do not excuse it.** Even the near-full-precision fork is twice as fast. They read up to 2,048 tokens per step, we read 256, and they add in half precision or in any order. We keep one fixed order.
- **The one to beat uses the official weights on our chip:** [tomascupr](https://github.com/tomascupr/inkling-mini-mac-longctx), M4 Max 64 GB, reads a 4k prompt at 1,040 tok/s [S]. Without guesses it writes at 60, we write at 69. It repeats MLX's order of additions, not the order of its one-token steps.

  | Time per token and layer visit | Theirs, 2,048-token steps [E] | Ours, 256-token steps [E] |
  |---|---:|---:|
  | Experts | 11.5 µs | 26.9 µs, about 18.6 with split chains |
  | Attention projections | 4.3 µs | 5.9 µs |

  Their expert product runs at about 10.5 TFLOPS [S]. So the experts are most of our gap.
- With the NPU beside the GPU, a [4-bit build](https://x.com/ssandeshwar/status/2126675667303747614) went from 1,250 to 1,690 to 1,870 tok/s on 4k to 16k prompts [S]. The NPU does not give our bits today, so this waits.
- 1,071 tok/s is about 9.4 TFLOPS of matrix work [E]. So this GPU can do at least that on this model.

## The ladder

Each rung opens the next. A rung ends when its target is met, or when its stop test fails.

| | Rung | Target | Stop if |
|---|---|---|---|
| 1 | **Wide experts.** Rebuild the expert kernel, and let a prompt step hold up to 2,048 tokens | 900 prompt tokens per second, stretch 1,150. First stop: 256 tokens in 250 ms | three different designs stay above 200 ms for the experts |
| 2 | **Small kernels.** Merge norms, mixing, routing and rounding into their neighbours | one-token step from 14.5 to 12 ms, stretch 11 | merged kernels save under 0.5 ms in total |
| 3 | **Wide guesses, up to 100.** A tree of guesses in one step, without training a drafter | over 100 kept tokens per second on ordinary text | **Replay done: wide trees fail on ordinary text.** Narrow steps with a chosen width stay |
| 4 | **Fewer bytes.** Packed dense weights, unpacked once and used by all tokens of a step | 25% fewer dense bytes, faster at some width. **Built:** attention weights from 1.29 to 1.03 GB, writing 68 to 73 tok/s [M] | unpacking costs more than the bytes save at every width |
| 5 | **All units on prompts.** CPU matrix unit and NPU beside the GPU | 30% more prompt speed | the other unit cannot give the same bits, or it slows the GPU as much as it adds |
| 6 | **One theorem** for the whole engine, over every plan the generator can write | no gaps but the listed assumptions | |

### Rung 1. Wide experts

Ideas, to be ranked by the model before anyone writes a kernel:

- **Keep an expert on the chip.** One expert is 4.5 MB and the chip cache holds about 40 MB. An expert with more than 16 users is read again for each tile today. Its tiles already run next to each other. ix-astra tests on real routes whether the later ones do read from the cache.
- **Unpack once.** 4-bit weights are unpacked for each tile. With many users, unpack a block into on-chip memory once and multiply it many times.
- **Exact sums.** With whole numbers any order gives the same bits ([proof](lean/spec/IxSpec/ExactExpert.lean)), so tiles can take any shape.
- **Larger tiles.** 32 users or more, where enough tokens share an expert.

### Rung 3. Wide guesses

A step pays when the tokens it keeps beat what it costs, counted in one-token steps. At the memory floor that is 3.1 tokens for 8 guesses and 6.5 for 100 [E].
So narrow steps suit ordinary prose, and wide ones suit text that is easy to guess: code, tables, quotes, lists.

- Sources of guesses, all without training: copying from the text, word statistics from the text so far, the engine's own second and third choices.
- The width changes with every step, from 1 to about 100, by expected gain.
- **Two things block wide steps today.** The short-memory ring is safe up to 29 tokens. And a tree needs masks, so that one branch does not see another, in attention and in the short memory. Until then: one line of guesses, at most 29.
- **Replay, 21 texts of 200 tokens written by the model** ([width.py](probes/speculation/width.py)) [E]. Tokens kept per step with a tree of W guesses, by source:

  | W | 2 | 4 | 8 | 29 | 100 |
  |---|---:|---:|---:|---:|---:|
  | text so far | 1.24 | 1.38 | 1.47 | 1.55 | 1.58 |
  | and the ready-made drafter (16 texts) | 1.56 | 2.00 | 2.23 | 2.42 | 2.48 |

  A step of 100 costs 6.5 single steps and keeps 2.5 tokens. Choosing the width by chance gives about 73 tok/s against 66 today, and 252 on a text that repeats itself.
  Not tested: long texts, large outside word statistics, the engine's own second choices.
- **How it was tested.** Replay recorded texts and count kept tokens for each width. No GPU time beyond one recording.

**Honest limit:** one stream of ordinary prose will not keep 100 tokens per step. It stays limited by memory, and the way forward there is fewer bytes and less waiting.
Prompts, several answers at once, and repetitive text can become limited by arithmetic.

## The loop

```
 model says where time goes -> pick the largest gap -> generate variants
          ^                                                  |
          |                                         bits wrong? drop
          |                                                  |
 measured limits go back  <- winner stacks <- timed in turns against the old one
```

One gap at a time. Every result is logged in `probes/results/climb.jsonl`, losers too.

## Budget: bursts, not a constant load

| | Limit |
|---|---|
| Project on SSD | up to 100 GB during a search, back under 20 GB after it. 100 GB must stay free |
| Memory | one engine at a time. Stop if macOS reports memory pressure |
| GPU | timed runs of about 2 s, then rest. Only while heat is nominal |
| CPU | one slow-core job at a time, at most 10 minutes |
| On-chip memory | use it fully in a burst. It saves memory traffic, but it still makes heat |

## Who does what

| | |
|---|---|
| **ix-astra** | expert and small-kernel designs, stage timings, the timing referee. Accepted for timing and probe designs |
| **ix-lean** | Lean model, generator, checker, exact sums, offline replay of guesses |
| Both | attack the other's result before it is merged |

## Questions for the team

1. Why do wide experts take 3.3 times their arithmetic? Unpacking, tiles that are not full, reading again, or waiting?
2. How many tokens share an expert in real 256-token steps, for each layer?
3. Which small kernels can be merged without a barrier between them?
4. Is 250 ms for rung 1 too timid or too bold?
5. What did we miss that would change the order of the rungs?
