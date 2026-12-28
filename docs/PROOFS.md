# What Lean proves, and what it does not

Short version: [README](../README.md).

## What Lean did here

107 theorems and lemmas [S], no `sorry`. They were used in four ways:

| Use | What it gave us |
|---|---|
| **Allow a shortcut** | An output word skipped by the table cannot win, given its error bounds. Guessing ahead prints the plain text however bad the guesses, if a step over many tokens equals single steps. Texts written together cannot change each other, if each has its own state. 12-bit packing gives back every value. Matrix products are the same for many tokens as for one, given two measured facts: how the matrix instruction adds, and that the compiler keeps the order |
| **Allow a change of order** | Attention in blocks of 4,096 changes nothing up to 4,096 tokens, for any rounding, and counts every position exactly once beyond |
| **Show the limit** | One token at a time cannot pass 105 tokens/s on this Mac if it reads all its weights from memory, with dense weights in 16 bits. With 12 bits the same sum gives about 117 [E]. That is why we work on several tokens per step |
| **Find bugs** | Writing down the assumptions of the drafting proof exposed a bug in the program that no test had hit |

**What Lean does not do here:** it does not verify the Swift and Metal code itself. The proofs are about models of the code, written by hand. The link is made by tests:
a [checker](../checker/README.md) compares compiled kernels formula by formula, and a [gate](../scripts/gate.sh) compares whole runs byte by byte. Details: [What is proved](PROOFS.md#what-is-proved).

## What is proved

Green is proved in Lean. Amber is tested bit for bit. Red is not established yet.

```mermaid
flowchart TB
  GOAL["The fast engine prints the same tokens<br/>as running one token at a time"]
  DL["Guessing ahead changes nothing<br/>DraftLoop.engine_eq_plain"] --> GOAL
  HD["The winner always survives the head screen<br/>SumError.certified_head"] --> GOAL
  RG["Rings never lose a needed row<br/>conv_ring_roomy, local_ring_roomy"] --> DL
  CH["A step over many tokens<br/>equals single steps"] --> DL
  MM["Matrix products<br/>SumOrder.one_token_eq_chunk"] --> CH
  AN["Attention, norms, controllers"] --> CH
  FA["Measured facts: how the matrix instruction adds,<br/>compiler keeps the order"] --> MM
  EC["Error constants in the head kernel<br/>argued in comments"] --> HD
  GAP["Lean models match<br/>the Swift and Metal code"] --> GOAL
  classDef proved fill:#1f6f54,stroke:#0f3d2e,color:#ffffff
  classDef tested fill:#9a6700,stroke:#5c3d00,color:#ffffff
  classDef open fill:#8b2c2c,stroke:#561a1a,color:#ffffff
  classDef gpu fill:#1f4f82,stroke:#0e2b4a,color:#ffffff
  classDef mem fill:#17635f,stroke:#0b3a37,color:#ffffff
  class DL,HD,RG,MM proved
  class CH,AN,FA tested
  class GAP,EC,GOAL open
```

| Claim | Status | Where |
|---|---|---|
| 4-bit rounding picks the nearest value, in 32-bit floats | proved | [QuantE2M1](../lean/spec/IxSpec/QuantE2M1.lean) |
| Matrix products: many tokens equal one at a time, for any rounding | proved, from the measured facts | [SumOrder](../lean/spec/IxSpec/SumOrder.lean) |
| One token at a time stays below 105 tokens per second, with any mix of GPU, CPU and NPU | proved for dense weights in 16 bits, if a step reads all its weights from memory at the measured speed. Not redone for 12 bits | [Engine](../lean/spec/IxSpec/Engine.lean) |
| A 4-bit expert sum, before its two final factors, is an exact 64-bit integer, in any order of its blocks | proved, not used by a kernel yet | [ExactExpert](../lean/spec/IxSpec/ExactExpert.lean) |
| Guessing ahead prints the plain text, for any drafter | proved, if many tokens equal one at a time, each token reads only its window, the GPU repeats itself, and a step's token numbers do not change before it ran | [DraftLoop](../lean/spec/IxSpec/DraftLoop.lean) |
| Several texts at once: each ends as if it ran alone, whatever the schedule | proved, if each text has its own state | [Together](../lean/spec/IxSpec/Together.lean) |
| Next turn of a chat on kept caches: the text is that of a full reread, whatever ran past the stop token | proved, with the assumptions of guessing ahead, so for `IX_EXACT=1` only: by default a reread adds up old answers in the order of prompts. Where the program cuts the text is tested | [Turns](../lean/spec/IxSpec/Turns.lean) |
| Time of a drafting round, and the most that each idea can save | arithmetic proved. The time model is a fit to measured checks and is tested on three other runs, not proved | [Round](../lean/spec/IxSpec/Round.lean) |
| Global attention in blocks: no change up to 4,096 positions, every position counted once beyond | proved | [Blocks](../lean/spec/IxSpec/Blocks.lean) |
| 12-bit packing gives back every value of a row whose exponents span at most 16 values. Other rows stay unpacked | proved | [RowWindow](../lean/spec/IxSpec/RowWindow.lean) |
| Skipped output rows cannot win, rounding included | method proved | [NoLoss](../lean/spec/IxSpec/NoLoss.lean), [SumError](../lean/spec/IxSpec/SumError.lean) |
| The same with a temperature and noise: a skipped row loses even with its own noise | method proved, if the GPU's tanh is as accurate as Apple states and every kernel computes a score the same way. Says nothing about the quality of the noise | [NoisyScreen](../lean/spec/IxSpec/NoisyScreen.lean) |
| Compiled chunk kernels of a layer visit: many tokens equal one at a time | checked symbolically at key sizes and positions. Not covered: the tile planner, attention in blocks. The checks of chunk attention are from before it worked in blocks | [checker](../checker/README.md) |
| The whole engine: many tokens equal one at a time | tested | [Checking a change](../README.md#checking-a-change) |
| The engine computes the published model | tested on one text | [Accuracy](../README.md#accuracy) |

**The main gap:** the Lean models were written by hand after the code. No tool checks yet that the two match.

The proofs use no `sorry`. Those about 12-bit packing ([RowWindow](../lean/spec/IxSpec/RowWindow.lean)) use `bv_decide`, which also trusts Lean's compiler. The others need only Lean's standard axioms. To check them:

```sh
cd lean/spec
lake exe cache get        # prebuilt Mathlib; do not build it from source
lake build
lake env lean scripts/axioms.lean
```
