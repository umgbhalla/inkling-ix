# Experiments: what worked and what did not

Short version: [README](../README.md).

## Research checkpoints

Each checkpoint is one finding, what was built from it, and what it changed. Later ones build on earlier ones.

```mermaid
flowchart LR
  M["Measure"] --> F["Finding"]
  F --> A["Argue or prove<br/>the output stays the same"]
  A --> B["Build it"]
  B --> C{"Same output,<br/>and faster?"}
  C -->|"yes"| K["Checkpoint"]
  C -->|"no"| D["Drop it,<br/>keep the result"]
  K --> M
  D --> M
  classDef proved fill:#1f6f54,stroke:#0f3d2e,color:#ffffff
  classDef tested fill:#9a6700,stroke:#5c3d00,color:#ffffff
  classDef open fill:#8b2c2c,stroke:#561a1a,color:#ffffff
  classDef gpu fill:#1f4f82,stroke:#0e2b4a,color:#ffffff
  classDef mem fill:#17635f,stroke:#0b3a37,color:#ffffff
  class K proved
  class D open
```

| # | Found | Built | Changed |
|---:|---|---|---|
| 1 | Memory reads top out at 510 GB/s, and one token needs 5.66 GB. [Evidence](../probes/results/CLEAN.md) | Weights mapped straight into the GPU. Work ranked by bytes read | A known limit: 88 tokens/s [E] with plain reads |
| 2 | Fast code needs something slow and readable to be compared with | CPU reference with every rounding step of the model. [ref/](../ref/README.md) | Every kernel has values to match |
| 3 | Small steps ran on a few GPU threads while the rest sat idle | Controllers, block mixing and router spread over many threads | 32.4 → 53.3 tokens/s |
| 4 | A 5-bit copy of the output head leaves 5 of 200,058 rows in the median. [Evidence](../probes/results/REAL-ACTIVATIONS.md) | Certified output head, with a proof that the winner stays in | 53.3 → 56.7 tokens/s, limit up to 99 [E] |
| 5 | 4-bit rounding only needs comparisons with midpoints, and those are exact in 32-bit floats | Rounding and weight unpacking done in registers, without tables | 56.7 → 65.8 tokens/s, with fused norms |
| 6 | Apple's matrix instruction adds as one left-to-right chain. [Evidence](../probes/chunk-mm/README.md) | One order of additions for single tokens and prompt chunks | Prompts 280 → 365 tokens/s, same bits at every chunk size tested |
| 7 | Most expert groups in a chunk are small and left wide tiles half empty | Tiles for 2, 4, 8 and 16 tokens | Prompts 365 → 401 tokens/s. An 8-token step fell from 106 to 59 ms |
| 8 | Neighbouring tokens share experts: 28.8 different ones for 8 tokens, not 51.6 | Several guesses checked in one step. Copy drafting | 2.0 to 2.8 times faster on repeating text |
| 9 | The published drafter's confidence can be trusted, but its guesses are weak on Base. [Evidence](../probes/speculation/README.md) | Guess count chosen by confidence. Drafter call cut from 8.3 to 3.2 ms | About break-even, so off by default. Not pursued further |
| 10 | Changing only the order of additions moves predictions as far as the reference does. [Evidence](../probes/results/LONG-ACCURACY.md) | A control run next to every long accuracy test | The gap to the reference is explained, no visible loss |
| 11 | Writing down the assumptions of a proof exposes host bugs | Drafting loop proved. Each step now owns its token numbers | One bug fixed that no test had hit |
| 12 | Kernels re-read the same values, and prompt chunks sent one GPU command per token | Values kept in registers, loops unrolled, one command per chunk | Writing 66.5 → 69, prompts 401 → 430 tokens/s, then about 7% less prompt time in a paired test |
| 13 | Experts with many readers in a prompt chunk were served 8 rows at a time | 32 rows per group, with each result of a tile proved to have exactly one writer | 1,208-token prompt 2.49 → 1.90 s, 485 → 636 tokens/s, same tokens |
| 14 | 81% of the dense attention rows fit in 12 bits per value without loss | Packed copy, every value checked when it is built | Writing 68 → 73 tokens/s, same tokens |
| 15 | A step for 8 tokens costs about 3 single steps, and nothing ties those tokens to one text | One set of caches per text. [Proof](../lean/spec/IxSpec/Together.lean) that the schedule cannot change a text | 8 texts at once: 212 tokens/s in total |
| 16 | Experts with one to four readers fetched their inputs again for every row | Two rows per thread share one read | 8 texts at once 212 → 235 tokens/s, same tokens |
| 17 | Past 1,024 tokens, attention read memory at a seventh of its speed: 24 groups for 40 cores, each key read three times. [Evidence](../probes/context/README.md) | Blocks of 4,096 positions, three query heads per group | At 65,536 tokens 46 → 22 ms per token |
| 18 | In checks of up to 8 tokens, experts with 5 to 8 readers took 8.4 ms for 1.6 ms of reads | Two narrow jobs instead of one wide one, and the RedHatAI drafter | Python code 133 → 145, reasoning 112 → 126 tokens/s, same tokens |
| 19 | Every chat turn ends in the same header, so the first copy guesses of an answer came from an old header and mostly failed | Only tokens of the answer count as a match | Five chats with several turns and short answers: 3,331 → 3,012 ms, about 11% faster, same tokens |
| 20 | Attention for one token uses 24 of 40 cores, while the gate projection waited in the stage before it. [Evidence](../probes/megakernel/README.md) | Both run side by side, then a small kernel applies the gate | Writing 73.4 → 75.8 tokens/s, at 1,168 tokens 61 → 62.5, same bits. Steps that check guesses are unchanged |
| 21 | Checks of guesses: attention weights lay in an order made for one token, position scores used 128 threads per head, and the gate projection waited beside other large reads. [Runs](../probes/results/clean/FL-check-stack-8-ids1168/run-1.out) | Weights packed per lane (1 GB more memory), 512 threads, and the gate beside the queries | At 1,160 tokens a check of 8 takes 36.3 → 33.7 ms and a check of 4 takes 28.2 → 25.6 ms, at 18 tokens a check of 8 takes 32.1 → 30.7 ms, same bits |
| 22 | Small stages on one core cost time, not memory: 92 of them are gone from each token. [Runs](../probes/results/clean/PS-plain-1-ids26/run-1.out) | The controller norm runs inside the mix before it, the gate product inside the output projection, and one SIMD group rounds each block | A token takes 12.8 → 12.6 ms, at 1,167 tokens 15.6 → 15.4 ms, a check of 8 saves 0.18 ms, same bits |
| 23 | With few groups the attention stage waits for one group, not for memory. [Runs](../probes/results/clean/FL-astra-one32-1168/run-1.out) | More threads per group score the rows. The eight chains that add up the values stay as they were | At 1,167 tokens one token takes 15.4 → 13.6 ms, at 256 13.2 → 12.8. Checks of 2 to 5 tokens save 2.0 to 2.2 ms at 1,160 tokens, same bits |
| 24 | In a check the output projection, the short conv and its history were three stages with waits between them. [Runs](../probes/results/clean/FL-metal-woconv-8/run-1.out) | One kernel does all three, for checks of 2 to 8 tokens | At 1,160 tokens a check of 8 saves 0.10 to 0.17 ms and a check of 4 saves 0.05 to 0.16 ms, same bits. No limit was set before the run |
| 25 | Checks of guesses still had stages with fewer groups than cores, and routing and planning waited for each other. [Runs](../probes/results/clean/CS2-team3_24-8/run-1.out) | The wide attention groups also serve checks of 6 to 8. One group routes a whole check and plans its expert tiles. The controllers work in groups of 8 rows | At 1,160 tokens checks of 6 to 8 save 0.40 to 0.49 ms from attention, 0.10 to 0.12 from the plan at 8 and 0.04 to 0.05 at 4, and 0.02 to 0.16 from the controllers, same bits |
| 26 | A check encoded ahead was tied to one place in the text, so about one in five was not ready, and the next draft was encoded only after the check. [Runs](../probes/results/clean/FL-pool-qa-dflash2/run-1.out) | One check for every guess count is kept ready and gets its place in the text when it is sent. The next draft is encoded while the check runs | With the drafter 0.94% and 0.92% faster on average in two passes over 24 kinds of text, 17 of 24 kinds faster, same tokens in all 48 runs, with a temperature, and past 8,192 tokens |
| 27 | Reading a prompt spent more and more time in attention: 256 tokens took 327 ms at the start and 507 at 9,472. [Runs](../probes/results/clean/FL-mx-10k/run-1.out) | Prompts are read on the matrix units, in another order of additions. Written tokens keep the exact order, and `IX_EXACT=1` keeps it for prompts too | 10,000 tokens take 17.2 → 13.3 s of GPU time, 256 tokens stay at 330 to 344 ms. Changes bits. As close to the [CPU reference](../probes/results/LONG-ACCURACY.md) as before |
| 28 | The output head screened the tokens of a check one group at a time | One matrix screen for a check of 4 to 8 tokens, then every survivor is scored exactly. [Runs](../probes/results/HEAD-MATRIX.md) | With the drafter 1.2% and 1.1% more tokens/s in two passes over 24 prompts. Same bits |
| 29 | Reading prompts, the 4-bit expert kernels for 16 and 8 tokens looked up each weight scale twice, in two SIMD groups. [Lab](../probes/flame/row-lab/README.md) | One SIMD group keeps two sums and shares the scale. Half as many threads, same order of additions | 256 tokens 8.2 to 11.2 ms of 344 faster in paired steps. 10,000 tokens 13.4 → 12.8 s of GPU time, mean of 2 runs each. The form for 8 tokens came later: up to 3.2 ms more, 16 of 16 pairs faster. Same bits |
| 30 | The eight parts of a matrix attention sum were joined in three rounds, the last by one SIMD group | Two rounds, and all eight groups finish the output. The same tree of additions, 13 lines less | 256 tokens at the start 0.1 to 3.1 ms of 292 faster, 8 of 8 pairs. No clear change at 9,728. Same bits |
| 31 | A prompt step of 256 tokens reads each layer's weights once for 256 tokens. [Runs](../probes/results/clean/FL-c512-10k-1-new/run-1.out) | Steps of 512 tokens. The local ring grows to 1,536 rows, and the expert planner keeps one bit per token and expert. With little memory the step gets smaller by itself | 10,000 tokens 12.69 → 12.08 s of GPU time, same bits. Costs 0.73 GB more memory [S] |
| 32 | The 4-bit weights were multiplied by 2^14 one pair at a time while decoding. [Lab](../probes/flame/row-lab/THIN.md) | The scale carries the 2^14 once. A power of two only moves the exponent, checked for all 20,971,520 products of the Instruct model | 512 prompt tokens 4.6 to 7.9 ms faster of 557 and 635, 16 of 16 pairs. Checks of 4 and 8 tokens 0.04 to 0.29 ms faster from the tiles of 2. Plain tokens unchanged. Same bits |
| 33 | Layer 0 attends from the token embedding alone, so its input and its six projections depend only on the token id. The idea is from [Precomputing the first layer](https://arxiv.org/abs/2402.13388). [Runs](../probes/results/clean/FL-first-1-0v2b/run-1.out) | A table of the rounded projections of all 200,058 ids, written in 6 seconds, and the embedding norm fused with its lookup. Three waits fewer per step. Every row checked against the 8-token kernels, samples at 1, 2, 4 and 16 tokens | Medians of two runs in both orders: one token 0.04 to 0.07 ms faster of 14.5, a check of 4 0.05 to 0.19 of 25.7, a check of 8 0.11 to 0.24 of 35.8, 512 prompt tokens 2.2 to 8.2 of 573. Same bits. Costs 3.4 GB more memory and disk [S] |
| 34 | Some arithmetic in every kernel depends only on the weights or on a constant, yet ran for every token. [Runs against main](../probes/results/clean/FL-fold-total-1/run-1.out) | Queries of the residual mix stored already divided by 48. Expert scales carry the powers of two of both decodes, so an FP8 byte becomes a float with one shift instead of a table read (the kernels for two to four users keep the table, which wins there). Division by a constant or a shared sum is a multiply and one exact correction. Activation quantiser rounds by adding and subtracting a large float | Medians, both orders, three runs (two for the prompt): one token 0.27 to 0.58 ms faster of 14.75, a check of 4 0.28 to 0.39 of 25.6, a check of 8 0.23 to 0.36 of 35.6, 512 prompt tokens 8.5 to 8.7 of 570. Same bits: [the division was tried on every float](../probes/fold/divide.metal) and differs only below about 2^-100. 300 tokens, four runs each: plain 65.1 to 77.8 before and 79.3 to 79.8 after, drafter 105.2 to 117.0 before and 107.0 to 117.9 after. The low values are slow phases of the GPU |

All results are [M] unless marked. The first controller change altered some orders of addition, so its tokens differ from the first version.

### Where the speed came from

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#3b7dd8, #e08a2e"}}}}%%
xychart-beta
  title "Writing, tokens per second (llama.cpp: 42.6)"
  x-axis ["first run", "controllers", "router", "5-bit head", "rounding", "experts", "one order", "loops", "12 bits"]
  y-axis "tokens/s" 0 --> 80
  bar [32.4, 41.8, 53.3, 56.7, 62, 65.8, 66.5, 69, 73]
  line [42.6, 42.6, 42.6, 42.6, 42.6, 42.6, 42.6, 42.6, 42.6]
```

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#3b7dd8, #e08a2e"}}}}%%
xychart-beta
  title "Reading a 1,208-token prompt, tokens per second (llama.cpp: 360)"
  x-axis ["one by one", "32 at a time", "128", "256, matrix unit", "thin tiles", "parallel chains", "32-row experts"]
  y-axis "tokens/s" 0 --> 680
  bar [49, 195, 280, 365, 401, 430, 636]
  line [360, 360, 360, 360, 360, 360, 360]
```

The orange line is llama.cpp. The GPU on this Mac is [sometimes slower for a while](../probes/results/GPU-SLOW-PHASES.md), so these are runs at normal speed.

### Dropped, with the reason

| Idea | Finding |
|---|---|
| Losslessly compressed expert weights | 3.97 bits of information in 4 bits: nothing to gain |
| Attention on the matrix unit | 4 times faster alone, but its one-token form is slower and would cost writing speed |
| Skipping expert columns with zero input | Proved exact, but saves at most 12.7% of the bytes |
| Drafting with one loop pass of the model itself | A guess would cost 0.58 of a full step [E] |
| Mixing loop passes of several tokens in one step (WaveFront, LoopSpec, CopyLoop) | 65 to 68 tokens/s against 71 for plain writing and 136 with the incoai drafter, on four Python prompts [M]. [Report](../probes/pipeline/RESULTS.md) |
| The published DSpark drafter | Slower than DFlash2 on both Python code and reasoning [M]. [Report](../probes/dspark/RESULTS.md) |
| Two drafters at once, keep the better guess | 7 to 10% slower: the second draft costs more than it finds [E, replay]. [Report](../probes/speculation/README.md) |
| A kernel that reads each expert only once on long prompts | Reading experts again costs 0 to 1.5% [M]. [Report](../probes/wide-expert/RESULTS.md) |
| Four other kernels for experts with few readers | None saved the 5% we asked for. The best: 1.7% less time for a check of 8 tokens, but 0.6% more for 4 [M]. Experts are 54% of the GPU time of a check of 8. [Report](../probes/narrow/RESULTS.md) |
| Prompt steps of 512 tokens instead of 256 | 7.7 to 9.0% less time [E], and we asked for 10%. [Report](../probes/stage-split/RESULTS.md) |
| Top-p | Reading the full output head for it would make a plain step about 14% slower [E]. Min-p and top-k could be cheap if few draws need a second pick [E, that share is not measured]. None is built. [Plan](../packets/D-TOP-P.md) |
| Encoding more checks ahead on the CPU | 86.5 → 86.7% of checks were ready in time: no gain [M] |
| A smarter number of guesses | The rule we tried was about 2% slower. Perfect hindsight would give up to 22% more, but no rule is known that gets near it [E, replay] |
| One token's attention split over all 40 cores | 6 to 25 µs slower per layer visit at every length tested [M]. [Report](../probes/megakernel/README.md) |
| One kernel that does the work of several small ones | Changing kernels costs nothing measurable, and the combined kernel was slower [M]. [Report](../probes/megakernel/README.md) |
| Residual mixing in 3 groups, rounding with all reads first, SwiGLU inside the expert kernel | 1.02 to 1.11 times faster, no gain, and about 0.05 ms per token [M, the last one E]. All below the limits set before the tests. [Report](../probes/megakernel/README.md) |
| Two rows per thread in the one-token expert kernel | 0.19 to 0.54 ms slower per token, three versions [M] |
| Second expert product, sum of slots and epilogue in one kernel | 0.03 to 0.04 ms slower per token [M] |
| Scores of the residual mix computed one stage earlier | 0.2 ms faster in one order, 0.3 to 0.5 slower in the other [M] |
| Controller matrices of a check in groups of 8 rows instead of 16 | 0.04 to 0.15 ms faster at 8 tokens, 0.07 to 0.09 at 4, limit 0.08 in both orders [M] |
| Encoding a check for every possible guess count ahead of time | At most 0.25 ms per round, limit 0.30 [M] |
| Head screen in matrix form, with a full read for tokens that keep over 16,384 candidates | Saves 0.34 to 0.48 ms per check of 4 to 8. But 338 of 2,482 tokens of prompt text needed the full read, against 6 of 3,096 tokens written by the model. Replaced by the form of row 28, which scores every survivor instead [M] |
| Local attention in checks with fewer barriers, or one shared maximum | Faster in one order and slower in the other, twice each, same bits [M] |
| Dense prompt layers in tiles of 64 tokens instead of 32 | 22 ms slower per 256 tokens, same bits. The group memory is full at 32 KB [M] |
| The same shared scale for the 8-bit prompt experts | 10 of 16 pairs faster, −0.99 to +1.71 ms: noise [M] |
| Prompt experts with 64 rows or 32 tokens per group | No gain, −2.6 to +0.5 ms of 344. 32 KB of group memory is the limit [M] |
| Experts on the matrix units, in half precision or as exact integers | 4.2 and 8.0 ms slower for one token, 12.5 and 38.1 ms slower for a check of 8 [M] |
| One kernel that stays alive over the controller stages instead of waits between kernels | 0.65 to 0.72 ms slower per token at 26 and 1,168 tokens, same bits. A forced timeout is recovered by running the token again [M] |
| Matrix units for the attention of checks | Only a check of 8 at 1,160 tokens gains, 1.03 ms. A check of 4 loses 0.48 to 0.90 ms, a check of 8 at 26 tokens 0.80 to 0.86, one token 0.10 to 0.76. Both ways of writing must use one order, so it stays out [M] |
| Reading the experts of the next visit early, beside attention | The routes can be guessed (61 to 73% right), but one token takes 0.09 to 1.04 ms longer in both orders, for 256 KB or 1 MB per expert. Most runs had other CPU load [M] |
| Matrix units for the attention of a single token, three forms | Same bits as the matrix form for chunks, but 0.27 to 1.25 ms slower per token. The chunk form itself takes 18.5 instead of 80.3 ms for 256 prompt tokens and changes bits [M] |
| One attention group for two neighbouring tokens, checks of 6 to 8 | 1.3 to 2.3 ms slower per check [M] |
| Larger attention groups for a check of 8, four shapes | Best one 0.26 to 0.46 ms faster, under the limit of 0.40 in one order [M] |
| Expert plan of a check in one kernel | 0.10 to 0.12 ms faster at 8 tokens, 0.097 in one order, limit 0.10. 0.04 to 0.05 at 4 [M] |
| The 5-bit head screen for 8 tokens at once | 3.2 ms against 1.9 for the full head: limited by arithmetic, not by memory [M] |

### Next checkpoints

1. Cover the tile planner and the output head with the checker.
2. Prove that attention, norms and controllers give the same bits for many tokens as for one.
3. Compute the 4-bit experts as exact integers, so the order of additions stops mattering.

Every result, good or bad, is one line in [climb.jsonl](../probes/results/climb.jsonl). Rejected GPU micro-changes are in [ENGINE-MICRO-REJECTS.md](../probes/results/ENGINE-MICRO-REJECTS.md).
