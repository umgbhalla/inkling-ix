# 20. Design: one model, one Mac, everything else generated

Labels: [M] measured, [S] source, [E] estimated or computed from measured numbers.

**Goal.** See [GOAL.md](../GOAL.md) for targets and order. Model the whole system in Lean. Prove that a change keeps the maths. Use the model to find what is worth building.
Raise tokens per second and hardware use on this Mac, with no measurable loss.

## The whole thing in one picture

```mermaid
flowchart TB
  N["NETWORK in Lean<br/>layers, sums, rounding rules"] --> P
  H["MAC in Lean<br/>memory, GPU, CPU, NPU<br/>with measured limits"] --> P
  P["PLAN<br/>how to run a step:<br/>order, tiles, unit, layout"]
  P --> F{"Floor low enough<br/>to be worth it?"}
  F -->|"no"| X["drop, no code written"]
  F -->|"yes"| G["GENERATE<br/>Metal kernel, Swift call, test"]
  G --> C{"Kernel = maths?<br/>bit test, then checker"}
  C -->|"no"| X
  C -->|"yes"| T["TIME it on the Mac"]
  T -->|"faster"| K["keep, stack the next on top"]
  T -->|"slower"| X
  T -->|"measured limits"| H
  K --> P
```

People and agents write three things: the network, the plan language, and a few inner-loop templates. The rest is generated.

## The two models

**Network** says *what*. Three levels, each proved equal to the one above or marked as a new rounding rule:

1. Exact maths over real numbers.
2. The same with every rounding named. This is what the engine must match bit for bit.
3. The plan: which thread adds what, in which order, from which memory.

**Mac** says *how fast at best*. It is a short list of measured limits:

| Part | Limit | Good for | Not good for |
|---|---|---|---|
| Memory, shared by all units | 510 GB/s read by the GPU alone [M] | | |
| Chip cache | over 840 GB/s for up to 40 MB [M] | data reused at once | weights: a step reads 5 GB |
| GPU | 15.6 TFLOPS [M] | all matrix products | |
| CPU matrix unit | 8.4 TFLOPS [M] | prompts, next to the GPU | writing one token at a time |
| NPU | 9.5 to 13.7 TFLOPS at about 2 W [M] | work that is limited by arithmetic | about 0.12 ms per call [M], and its 16-bit sums do not match our bits |
| SSD | loads weights once | | anything per token |

**GPU and NPU together read 385 + 107 = 492 GB/s, less than the GPU alone** [M, probes/results/CO-TDP.md].
So the NPU cannot speed up a step that waits for memory. It can only help where arithmetic is the limit.

## What Lean proves, and what it cannot

| Statement | Status |
|---|---|
| **Same maths.** Every plan gives the bits of level 2 | Pieces proved: sums, rounding, rings, drafting. No single theorem yet |
| **Floor.** A step that must read B bytes takes at least B / memory speed, on any mix of units | Proved, `Engine.memory_floor` |
| **One token at a time stays below 105 tokens per second** | Proved, `Engine.one_token_cap`, if a step reads all its weights from memory, with the dense weights at full size. That is an assumption, not a fact about the chip. The 12-bit weights are fewer bytes, so with them the limit is higher |
| **Safe.** No race, no read outside a buffer, no lost cache row | Rings proved. Races and reads checked per kernel |
| **Fast.** The kernel reaches its floor | Cannot be proved. Only timed |

The measured limits enter as assumptions. If a probe finds a higher limit, the floors move.

## Where speed is left

From `lean --run IxSpec/Engine.lean`, against the engine before the 32-row expert kernel and the 12-bit weights. It now writes 73 tok/s and reads a 1,208-token prompt at 636 tok/s [M]:

| Work | Now [M] | At most [E] | Limit | What closes the gap |
|---|---:|---:|---|---|
| Writing, one token at a time | 73 tok/s | 100 | memory | less waiting between kernels, fewer bytes |
| Writing, 8 tokens a step, every guess right and free | 195 [E] | 389 | memory | the same, and better guesses |
| Reading prompts, 256 tokens a step | 636, on a 1,208-token prompt | 1,763 at peak, 1,100 at the best rate we measured (10.4 TFLOPS) with [attention](21-prompt-attention.md) counted, which is optimistic | arithmetic | more of the matrix units, CPU or NPU beside the GPU |

- One token at a time keeps the matrix units about 5% busy even at the memory limit. No kernel changes that. Only more tokens per byte read does.
- **The largest gap is prompt reading, about 3 times.** The bound leaves out attention scores, so the true ceiling is lower.
- The 8-token row uses 28.8 different experts per visit, measured on one text. Less similar tokens need more: at 51.6 the bound is 259.
- These are estimates to rank plans, not hard bounds. Mean expert counts hide differences between layers. ix-astra is collecting real routes.

## One source, many outputs

| Generated from the network and a plan | Today |
|---|---|
| Sizes and byte counts | done: `scripts/sizes.py` reads them from the weight file |
| Metal kernels, one-token and many-token | by hand |
| Buffer lists and calls in Swift | by hand |
| Arguments of the checker | copied by hand from Swift |
| Bit tests | by hand |

Rules that keep it small:

- Lean 4 is the host language. No parser of our own.
- It covers this network on this Mac, nothing else.
- Hand-tuned inner loops stay, as templates. The generator fills in shapes, order, unrolling and layout.
- The generator is not trusted. The checker compares its kernels with the maths.

## Search, cheapest test first

| Step | Cost | Removes |
|---|---|---|
| 1. Floor from the model | under 1 ms [E] | plans that cannot win |
| 2. Generate and compile | seconds [E] | plans that do not fit the GPU |
| 3. Bit test on small inputs | seconds [E] | wrong kernels |
| 4. Time against the current kernel, taking turns | about 2 s per run [E], with rests | slow kernels |
| 5. Checker on symbols | 2 to 114 s on a slow core [M] | wrong kernels the bit test missed. Winners only |
| 6. `scripts/gate.sh` | about 3 minutes [M] | anything that breaks the whole engine |

## Keeping the Mac healthy

**Lean**, on one slow core [M]:

| | Time | Memory |
|---|---:|---:|
| File without Mathlib, such as Engine.lean | 3 s | 0.5 GB |
| File with a few Mathlib imports | 5 to 7 s | 1.2 to 1.7 GB |
| File with all of Mathlib | 13 s | 3.5 GB |

- The system model, the plans and the generator use no Mathlib. Only proofs about real numbers do.
- Never `import Mathlib`. Dropping it from two files cut the build from 18,471 jobs to 6,699.
- One Lean process at a time, on the slow cores, under the CPU lease. Never build Mathlib from source.
- The generator runs as a compiled program, not through the interpreter.
- QuantE2M1.lean still takes 56 s, because it checks its cases one by one. It is rebuilt only when it changes.

**Heat.** `scripts/budget.sh` must pass before a heavy run. Timed GPU runs last about 2 s, with a rest after each. If the heat state leaves nominal, everything stops.

**SSD.** Lean with Mathlib takes 7.7 GB, once, in the main checkout only. The weights are mapped, never copied.
The search keeps the recipe and the numbers of each variant and deletes its binaries. Limits: 100 GB stay free, the project may take 100 GB during a search and goes back under 20 GB after it.

## Build order

| | Step | Done when | Stop if |
|---|---|---|---|
| 1 | Both models and the floors in Lean | **done**, first version | |
| 2 | Split each floor by stage and compare with measured stages | the 4.5 ms gap of a one-token step has names | |
| 3 | Generate one kernel, the 4-bit expert, in today's order | same bits, same speed as by hand | more than 3% slower after two tries |
| 4 | The same with exact sums | timed | more than 3% slower and no shape wins it back |
| 5 | Checker compares kernels with the maths in Lean, not with each other | the expert passes | |
| 6 | Search over plans, prompt reading first | winners stack | |
| 7 | One theorem for the whole engine | no gaps but the listed assumptions | |
