# 19. Compounding: big changes under proof

Research of 2026-12-22. Nothing here is built yet. Labels: [M] measured, [S] source, [E] estimated or derived on paper.

## The rule

A change may enter the engine through one of two lanes.

| Lane | What changes | What must hold |
|---|---|---|
| **A. Same bits** | Only how the work is done | The checker (step 1) shows both kernels compute the same expression, and the bit tests pass |
| **B. Same maths, new rounding** | The written arithmetic, once | A Lean theorem about the new arithmetic, the long loss test with its control run, and a new reference result. After that, lane A applies again |

Anything that changes the formula itself (dropping experts, skipping loops, fewer bits) is neither, and stays out.

```mermaid
flowchart LR
  I["Idea"] --> Q{"Same<br/>expression?"}
  Q -->|"yes"| A["Lane A<br/>checker, bit tests"]
  Q -->|"no, same maths"| B["Lane B<br/>Lean theorem, loss test"]
  Q -->|"no"| X["Out"]
  A --> T["Time against the old build,<br/>taking turns"]
  B --> T
  T -->|"faster, or opens lane A wider"| K["Keep, start again from here"]
  T -->|"neither"| X
  K --> I
```

## Step 1. A checker for the real kernels

Today the proofs cover models written by hand. The missing link is the compiled code.

- `metal-objdump --disassemble` prints our kernels as LLVM IR. The five engine files are 13,384 lines [M].
- We compile with `-fno-fast-math`, and no float operation in that IR carries a fast-math flag [M]. So the written order of additions is still there.
- Sizes are fixed, because the engine runs one model. The checker can run a kernel on symbols at its real size. It needs no general loop proofs.
- One token against many needs no facts about `exp`, `sqrt` or `simd_sum`. They can stay unknown functions, if both sides call them on the same inputs.
  That covers attention, norms and controllers, which are only tested today.

Closest work [S]: [Volta](https://arxiv.org/abs/2511.12638) checks GPU kernels symbolically, over the reals and for NVIDIA.
[VeriTile](https://arxiv.org/abs/2612.23724) proves Triton kernels equal in Lean, modulo listed rewrite rules.
[2609.11356](https://arxiv.org/abs/2609.11356) checks bit equality from the order of reductions. We found nothing for Metal.

**Still trusted:** Apple's last compiler stage from this IR to machine code, the matrix instruction, and our reading of the IR. Bit tests stay.

**Hard parts:** the planner uses atomics and data-dependent loops, so it needs its own proof. Threads must be shown not to race.

**Stop if** the checker cannot show `gemv` equal to `gemm_prompt32`. That pair already has a Lean proof, so it is the first test.

## Step 2. Experts as exact integers (lane B)

In layers 0 to 19, every factor inside an expert sum is a small number on a fixed grid:

$$S_n=\sum_{b} s^x_b\,s^w_{n,b}\,I_{n,b},\qquad I_{n,b}=\sum_{k\in b} q^x_k\,q^w_{n,k}$$

- The 4-bit values are multiples of 1/2 up to 6. So $4I$ is a whole number of at most 2,304.
- Both scales are multiples of $2^{-9}$, at most 384 for inputs and 448 for weights.
- The whole sum is therefore a whole number of grid steps below $2^{53.8}$ for the first matrix and $2^{52.8}$ for the second. **It always fits in 64 bits, for any input** [E, to be proved in Lean].
- One block's term needs at most 20 significant bits, so a 32-bit float holds it exactly.
- The real weights are tamer. In a quarter of the experts in all 20 layers, the weight side needs at most 24.7 bits [M].

If the engine computes $S_n$ exactly and rounds once, the order of additions stops mattering.
Two float accumulators per chain, one for high and one for low bits, look sufficient [E]. The extra work is per block of 16, not per weight.

What it opens: any tile shape, any split over threads, skipping zero blocks, and CPU or GPU for the same row, all in lane A.
It also removes the need for the measured fact about the matrix instruction in these layers.

What it does not give: speed by itself. The bits change once. Layers 20 to 23 use 8-bit floats with free powers of two and are not covered.
Dense layers are not covered either. Certified rounding for bf16 costs 1.6 to 2.2 times the plain kernel in small batches [S, [Certunda](https://arxiv.org/abs/2612.12468)].

**Stop if** the exact kernel is more than 3% slower and no shape it allows wins that back.

## Step 3. Close the gap to memory speed (lane A)

| Tokens in the step | Now [M] | Bytes at 500 GB/s [E] | Gap |
|---:|---:|---:|---:|
| 1 | 15.1 ms | 10.1 ms | 5.0 ms |
| 2 | 20.9 ms | 14.0 ms | 6.9 ms |
| 4 | 29.0 ms | 19.9 ms | 9.1 ms |
| 8 | 42.0 ms | 28.3 ms | 13.7 ms |

These timings are from the older step benchmark. The engine now takes about 14.5 ms for one token.
The gap is where the search runs: fused kernels, fewer barriers, other tile shapes. With step 1 in place, a wrong candidate is rejected without a long test.

## Step 4. A drafter trained on Base

Guesses never change the text, so this needs no accuracy argument. It has the largest single effect.

| Tokens gained per step | Where it comes from | Today's 8-token step | At memory speed |
|---:|---|---:|---:|
| 2.59 | published drafter on Base [M] | 57 tok/s | 82 tok/s |
| 4.29 | the same drafter on Instruct, which it was trained for [M] | **95 tok/s** | **136 tok/s** |

All speeds are [E]: tokens divided by step time plus 3.2 ms for the drafter, always 8 tokens wide. Choosing the width by confidence does better.
The method and a training recipe are public [S, [DFlash](https://arxiv.org/abs/2602.06036)]. Training needs a rented GPU or long runs on this Mac. That is the owner's decision.

## How it compounds

| State | Fresh text, tok/s |
|---|---:|
| Today | 69 [M] |
| Step 4 alone | about 95 [E] |
| Steps 3 and 4, gap half closed | about 112 [E] |
| Steps 3 and 4, at memory speed | 136 [E], a ceiling and not a forecast |

Steps 1 and 2 add no speed. They make step 3 safe to automate.

## Killed on paper

| Idea | Why |
|---|---|
| Run several loop passes of different tokens in one layer visit | Reads the same bytes per token as a wider step with the same number of guesses in flight |
| Keep experts in the chip's cache between loop passes | 62% repeat, but about 0.9 GB of other expert weights are read in between |
| Correct rounding everywhere | 1.6 to 2.2 times slower where it was measured [S] |

## Order

1. Full check of the current `main`, which still has four engine changes without it.
2. Checker on `gemv` against `gemm_prompt32`.
3. In parallel: the Lean bound for step 2, and the training data plan for step 4.
4. Exact expert kernel, then the search.
