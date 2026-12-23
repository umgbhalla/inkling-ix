# D-SAMPLE: temperature and seed

Status: built. [M] measured, [E] estimated.

## How a token is drawn

```text
score(token) = 30 * tanh(logit / 30) / T  +  noise(token, position, seed)          the highest score is picked
```

With ideal Gumbel noise this would draw each token with exactly the model's probability at temperature T. That theorem is about ideal
noise. The real noise is a fixed function of three numbers (kernels/gumbel.h), has a 32-bit seed and is rounded to 32-bit floats. It
passed one frequency test per temperature, on one real position. There is no hidden state, so:

- the drafter uses the same noise for the position it guesses, and guesses what the big model will draw,
- guessing, prompt steps, kept caches and cut answers cannot change the text,
- the same text, temperature, seed and model give the same answer. The stop token and the length asked for only decide where it ends.

Without `--seed`, `ix` uses seed 0. `ix.py` draws a seed and shows it.

At T = 0 the old kernels run, untouched. T is 0, or 0.01 to 100: outside, scores of a drafter without a cap could overflow.
`reset SEED` starts a new chat with new noise. Not built: top-p, top-k and min-p.
The Instruct files set [temperature 1.0](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/generation_config.json) and name none of the three [S].
HF Transformers then adds [its own default, top-k 50](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/generation/configuration_utils.py#L618) [S]. We draw from the whole vocabulary, so compare with HF at top_k=0.

## Contract with the kernels

`NoiseArgs { uint pos; uint seed; float invT; }` comes after the usual arguments. `pos` is the absolute position of the token that is
chosen, so one more than that of the token just read. In a call for several tokens, token t uses `pos + t`.

| Kernel | Noise at buffer |
|---|---:|
| head_screen5f_final, head_screen_x2, x3, x4, x8_final | 8 |
| head_gather_final | 6 |
| head_full_fallback_final | 5 |
| argmax_part_final, for checks of 4 or more tokens | 3 |
| draft_pick_final | 9 |

All use one function for the score, compiled without fused multiply-add. The proof needs that.

## Proved, tested, open

| Claim | Status |
|---|---|
| A skipped row loses even with its own noise, ties included | method proved: [NoisyScreen](../lean/spec/IxSpec/NoisyScreen.lean). Assumes Apple's stated accuracy of tanh and the same noise everywhere |
| Drafting, prompt steps of 29, copy guesses: same text as one token at a time | tested at T 0.3, 0.7, 1.0: engine/tests/sample_same.py [M] |
| Next turn on kept caches equals a full reread, `reset SEED` equals a fresh start | tested at T 0.8: engine/tests/chat.py [M] |
| T = 0 gives the old text | full gate: Instruct 12 of 12, Base 11 of 11 [M] |
| The noise is accurate | against exact values on CPU and GPU, error at most 2.8e-6 [M] |
| Tokens come out as often as the model says | tested on one real position, 20,000 seeds at each temperature: chi-square with 63 degrees of freedom, p = 0.75 at T 0.7 and 0.71 at T 1.0. The position and the pass mark (p > 0.001) were fixed before drawing [M] |
| Every way of picking gives the same token for the same seed: single screen, 2, 3, 4, 8 at once, full read | 760,000 of 760,000 equal, in the same runs (probes/sample-dist on pk/P-SAMPLE-DIST) [M] |

**One bug was found on the way.** The screen for 2 to 8 tokens took the noise of a wrong token id from its second token on. That breaks
the assumption "same noise everywhere", and reading the kernel against the proof showed it. sample_same.py fails on that version.

## Cost

14 Instruct prompts, RedHatAI drafter, first 128 tokens, cool Mac [M]:

| Temperature | tokens/s | Time per token against T = 0 | Runs |
|---:|---:|---|---|
| 0 | 135.4 | | 2 per prompt |
| 0.7 | 126.0 | +7.6%, 95% interval +1.7 to +13.8 | 3 seeds per prompt |
| 1.0 | 120.3 | +12.7%, 95% interval +4.2 to +21.9 | 3 seeds per prompt |

- The noise itself is not the cause. Plain steps on the same text take 13.58 ms at T 0 and 13.64 with noise, 0.4% more [M]. Drawn tokens are harder to guess, so fewer guesses are kept.
- The intervals are paired by prompt, and wide: another temperature writes another text.
- **At T = 0 this build is as fast as the one before it:** 135.4 tokens/s for both, same tokens, 56 of 56 runs clean [M].
- The estimates made beforehand from recorded guesses were 9% and 18% slower.
