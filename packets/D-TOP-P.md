# D-TOP-P: can we add min-p and top-p?

Status: plan. No code, nothing run. [M] measured earlier, [S] source, [E] estimated.

**Answer: drop top-p. Min-p is nearly free, but nobody official asks for it either: build it only if the user wants it, off by default.**

## What the official settings say

The Instruct model comes with `do_sample: true, temperature: 1.0`, and **no top-p, min-p or top-k**
([generation_config.json](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/generation_config.json)) [S]. The model card names none of them, nor a temperature [S].
So with `--temp 1` we already sample the official way. Our own default is T = 0.

## The trick: draw first, filter afterwards

We pick the token with the highest score, capped logit / T + noise. Let S be the tokens a filter allows, and w the winner among **all** tokens.

- If w is in S, it is also the winner within S. **Done, nothing to repeat.** Ties too: lowest id first, in both cases.
- If not, pick again among S only, with **the same noise**.

With ideal noise the result is distributed as the model's probabilities restricted to S. So today's screen and its proof stay as they are, and a filter only adds the question "is w in S?".

## Min-p

A token stays if its probability is at least m times that of the top token. With c the logit after the cap, probabilities are proportional to exp(c / T), so the sum over the vocabulary drops out:

```text
keep  <=>  c >= c_max - d          d = -T * ln(m)          m 0.05: d = 3.0 at T 1, 2.1 at T 0.7
```

The softcap is no problem, since c is the logit **after** it. We need c of the winner, which is read in full anyway, and the exact c_max.

- **Plain steps and checks of 2 or 3 tokens:** the screen also keeps the rows that could hold c_max. That is the shortlist of T = 0, on Base 5 rows in the median and 143 at the 90th percentile [M]. For this it writes its bounds without noise too.
- **Checks of 4 or more:** all logits are there. One pass finds w and c_max together.
- **w not in S:** read the full head, or the logits already there, and pick again.

| Cost for a plain step of 13.64 ms [M] | [E] |
|---|---:|
| second pair of bounds, a few more rows, the test | 0.05 to 0.1 ms |
| picking again: about 1.9 ms for a full head, times the share of draws outside S. At a share of 3% | 0.06 ms |
| **Together** | **about 1%** |

The 1.9 ms is the head's time in a check of 4 tokens, measured by ix-astra (pk/D-NARROW) [M]. **The share is the open number.** The limit of 3% is 0.41 ms, so with 0.1 ms of fixed cost it may be at most 16%.

**Edge rule, the same on every path:** d is computed once on the CPU, as a 32-bit float. Keep if c >= c_max - d, computed in 32 bits without fused multiply-add. Equal stays in. c comes from the one function all paths use.
The top token always stays, so S is never empty. Same logits give the same S, with guessing on or off and at every width. HF compares rounded probabilities instead [S], so a token exactly on the edge may differ from HF.
Order as in HF: temperature first, then the filter [S].

## Top-p

A token stays if the tokens **above** it hold less than P of the probability. That needs the sum over all 200,058 tokens.

- **Full sum in every plain step:** the full head, about 1.9 ms or 14% [E]. Over the limit.
- **Often avoidable:** w is surely in S if it is the top token, or if its own probability is above 1 - P. The second needs an upper bound of the sum. The screen's 5-bit bounds give one, but it may be loose.
  To stay under 3%, at most about 1 step in 5 may need the full sum. Unknown.
- **Picking again** is rare: S holds at least P, so at P = 0.95 at most 5% of draws fall outside.
- **Checks of 4 or more:** the logits are there. One exponential per token of the vocabulary, about 1 to 2% [E].
- **Same text on all paths is harder:** the sum depends on the order of additions, so the order must be fixed, and every shortcut must agree with that sum to the last bit. More to prove than for min-p.

It costs more, needs more proof, and no official setting uses it. **Dropped,** unless the user asks.

## The drafter

A wrong guess costs time, never the text: the big model checks each token by its own rule. So the filter in the drafter is a choice. Proposal: **the same rule on its 16 candidates,** with its own top score and the same d. That costs nothing
measurable [E]. Without it the drafter sometimes guesses a token that the big model has just ruled out. The filter should raise the share of kept guesses, how much is unknown. Confidence is then computed over the candidates that stay.

## If the user wants min-p

1. **Look first, CPU only:** from recorded hidden states, the share of draws outside S at m 0.05 and 0.1, T 0.7 and 1.0. **Above 16%: stop.**
2. **Lean, before any kernel:** the winner of all, if in S, is the winner in S. And: rows dropped by the bounds without noise cannot be c_max.
3. **Build:** `--min-p M`, 0 < M <= 1. Without it, today's kernels run untouched.
4. **Tests:** sample_same.py and chat.py with min-p, a state where w is outside S, a token exactly on the edge, M = 1. One frequency test against the restricted probabilities.
5. **Speed:** T 0.7 with and without min-p, plain, on a fixed text. **More than 3% slower: not merged.** With the drafter the texts differ, so several seeds and the interval.
