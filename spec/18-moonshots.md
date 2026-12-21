# 18 · Moonshots: do not read bytes you can prove you do not need

All speeds are ceilings at 500 GB/s [E] unless tagged.

## The bar on this exact machine class (M4 Max 40-core, 64 GB)
- MLX, official weights: 39.3 tok/s [S].
- reflexivity engine, lossy IQ4_NL: 65.8 tok/s without drafting [unverified, HF blog in notes/hf-discussions.md].

## M1 Certified output head (token-exact)
Read a 6-bit head (0.36 GB) instead of 0.93 GB, prove which rows can still win, read only those in full.
Sampling: Gumbel-max with fixed seeded noise turns sampling into argmax, so the same bound covers temperature > 0.
Fallback: too many candidates -> read the full head. Evidence: probes/results/HEAD-SCREEN.md (proxy states).
Lean: screen_sound, the discarded rows cannot be the argmax.

## M2 Bit-identical speculation
With M1's fixed noise per position, the target's token is a deterministic function of (prefix, seed). Accept a draft iff it equals that token.
Output is then bit-identical to no speculation, stronger than L2. Cost: may accept fewer drafts than rejection sampling. Measure both.

## M3 Zero-skip experts (exact)
Expert inputs are fake-quantised to 4-bit (E2M1). Small values become exactly 0, and a zero input makes its whole weight column irrelevant.
Store experts column-first and skip those reads. Zero rate unknown: needs real activations. Kill below ~15%.

## M4 Lossless bf16 block code: spec/17.

## M5 Expert-aware drafting
Experts are the wall: 8 tokens hit 38-52 distinct experts [unverified], near the uniform prediction of 52.
Choose drafts by expected accepted tokens per new expert byte, not by probability alone.

## M6 Copy mode
For edits, code and quoting, prompt lookup gives long drafts for free. If every token is accepted:

| Tokens per step | GB | tok/s ceiling |
|---|---|---|
| 1 | 4.4 | 114 |
| 4 | 9.26 | 216 |
| 8 | 14.43 | 277 |
| 16 | 21.51 | 372 |
| 32 | 28.26 | 566 |

## M7 Never prefill twice
Save KV + conv state to SSD, keyed by token prefix + weights + cspec hash. 128K context is ~4.5 GB. Recompute ceiling is ~144 s; reload is about a second at several GB/s. Bit-exact by R2.

## Stack (M1 + M4)
No drafting: 4.40 GB/token -> 114 tok/s ceiling.
With 8-token steps at 3.84 accepted (Instruct figure, traps.md) and a 0.64 GB drafter: ~127 tok/s. M3 is extra.
Goal: **>= 100 tok/s exact on ordinary text, >= 300 in copy mode.**

## Killed
- 1-pass self-draft (spec/17).
- Running different loop passes of different tokens side by side to share weight reads: plain batching shares more for the same tokens in flight.

## First experiment
One instrumented run of the official weights, dumping final hidden states, expert picks and expert inputs. It decides M1, M3 and M5.
