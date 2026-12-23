# D-TOP-P: can we add min-p and top-p?

**Status: parked. Do not build without the user's wish. Top-p is dropped.** No code, nothing run. [M] measured earlier, [S] source, [E] estimated.

**Answer: drop top-p. Min-p is nearly free, but the model's files do not ask for it either: build it only if the user wants it, off by default.**

> **Two traps for whoever builds it,** found by ix-astra. Today's kernels alone are not enough.
> 1. **c_max is not the row with the highest logit.** The GPU's tanh may swap two close values. So keep every row whose upper bound **after the cap, with the margin of NoisyScreen, before the noise** reaches the best such lower bound.
>    Then take the highest exact c among them.
> 2. **The kernels store the final score, not c.** Save c as its own number, or compute it again from the logit. Taking the noise off and multiplying by T does not give c back, because of rounding.

## What the official settings say

The Instruct files set `do_sample: true, temperature: 1.0` and name no top-p, top-k or min-p ([generation_config.json](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/generation_config.json)) [S]. The model card names none either [S].
**That is not the same as "no filter".** HF Transformers fills the gap with [its own default, top-k 50](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/generation/configuration_utils.py#L618) [S]. `ix --temp 1` follows the stated temperature and draws from the whole vocabulary.
To compare with HF, set top_k=0 there. Our own default is T = 0.

## The trick: draw first, filter afterwards

We pick the token with the highest score, capped logit / T + noise. Let S be the tokens a filter allows, and w the winner among **all** tokens.

- If w is in S, it is also the winner within S. **Done, nothing to repeat.** Ties too: lowest id first, in both cases.
- If not, pick again among **all** rows of S, with **the same noise**. The shortlist of the first draw is not enough: the row that set its limit may be the one that is ruled out.

With ideal noise the result is distributed as the model's probabilities restricted to S. So today's screen and its proof stay as they are, and a filter only adds the question "is w in S?".

## Min-p

A token stays if its probability is at least m times that of the top token. With c the logit after the cap, probabilities are proportional to exp(c / T), so the sum over the vocabulary drops out:

```text
keep  <=>  c >= c_max - d          d = -T * ln(m)          m 0.05: d = 3.0 at T 1, 2.1 at T 0.7
```

The softcap is no problem, since c is the logit **after** it. We need the exact c of the winner and the exact c_max, see the two traps.

- **Plain steps and checks of 2 or 3 tokens:** the screen also keeps the rows that could hold c_max. That is about the shortlist of T = 0, on Base 5 rows in the median and 143 at the 90th percentile [M]. For this it writes its bounds after the cap without noise too.
- **Checks of 4 or more:** all logits are there. One pass finds w and c_max together.
- **w not in S:** read the full head, or the logits already there, and pick again.

| Cost for a plain step of 13.64 ms [M] | [E] |
|---|---:|
| second pair of bounds, a few more rows, the test | 0.05 to 0.1 ms |
| picking again: about 1.9 ms for a full head, times the share of draws outside S. At a share of 3% | 0.06 ms |
| **Together** | **about 1%** |

The 1.9 ms is a stand-in: the whole head in a check of 4 tokens took 1.94 ms in a profile (pk/D-NARROW) [M]. One full read for a single token was not measured. **The share is the open number.** The limit of 3% is 0.41 ms, so with 0.1 ms of fixed cost it may be at most 16% [E], if the 1.9 ms holds.

**Edge rule, the same on every path:** d is computed once on the CPU, as a 32-bit float. Keep if c >= c_max - d: one 32-bit subtraction, then the comparison, without fused multiply-add. Equal stays in, so at m = 1 all tied top tokens stay. m = 0 means off: today's kernels. c comes from the one function all paths use.
The top token always stays, so S is never empty. Same logits give the same S, with guessing on or off and at every width. HF compares rounded probabilities instead [S], so a token exactly on the edge may differ from HF.
Order as in HF: temperature first, then the filter [S].

## Top-p

A token stays if the tokens **above** it hold less than P of the probability. That needs the sum over all 200,058 tokens.

- **Full sum in every plain step:** the full head, about 1.9 ms (same stand-in) or 14% [E]. Over the limit.
- **Often avoidable:** w is surely in S if it is the top token, or if its own probability is above 1 - P. The second needs an upper bound of the sum. The screen's 5-bit bounds give one, but it may be loose.
  To stay under 3%, at most about 1 step in 5 may need the full sum. Unknown.
- **Picking again** is rare: S holds at least P, so at P = 0.95 at most 5% of draws fall outside.
- **Checks of 4 or more:** the logits are there. One exponential per token of the vocabulary, about 1 to 2% [E].
- **Same text on all paths is harder:** the sum depends on the order of additions, so the order must be fixed, and every shortcut must agree with that sum to the last bit. More to prove than for min-p.
  Tokens with equal c also need a rule: all in or all out, or a fixed order.

It costs more, needs more proof, and the model's files do not name it. **Dropped,** unless the user asks.

## Top-k

HF's default of 50 fits the same trick: w is in S if fewer than 50 tokens have a higher c. Only the 50th highest c is needed, no sum. Not worked out further, **parked with min-p.**

## The drafter

A wrong guess costs time, never the text: the big model checks each token by its own rule. So the filter in the drafter is a choice. Proposal: **the same rule on its 16 candidates,** with its own top score and the same d. That costs nothing
measurable [E]. Without it the drafter sometimes guesses a token that the big model has just ruled out. The filter should raise the share of kept guesses, how much is unknown. Confidence is then computed over the candidates that stay.

## If the user wants min-p

1. **Look first, CPU only:** from recorded hidden states, the share of draws outside S at m 0.05 and 0.1, T 0.7 and 1.0. Measure one full read of the head too. **Above 16%, or the limit that follows from it: stop.**
2. **Lean, before any kernel:** the winner of all, if in S, is the winner in S. And: with the cap's margin, rows dropped by the bounds without noise cannot hold c_max.
3. **Build:** `--min-p M`, 0 < M <= 1. Without it, today's kernels run untouched.
4. **Tests:** sample_same.py and chat.py with min-p, a state where w is outside S, a token exactly on the edge, M = 1. One frequency test against the restricted probabilities.
5. **Speed:** T 0.7 with and without min-p, plain, on a fixed text. **More than 3% slower: not merged.** With the drafter the texts differ, so several seeds and the interval.
