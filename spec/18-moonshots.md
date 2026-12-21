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

## Proof status (lean/spec, no sorry, standard axioms only)

| Idea | Theorem | What the engine still owes |
|---|---|---|
| M1 | NoLoss.screen_sound, bounds_transfer, screen_error | Row error norms rounded up; a proved bound on the screen's own float error; the final cap, temperature and noise computed monotonically |
| M2 | NoLoss.spec_bit_identical | Same bits for a token whether run alone or in a batch |
| M3 | NoLoss.zero_skip (over the reals) | Float version: a fixed-order chain starting at +0 is unchanged by adding a zero product. To be proved. Repacking columns into other SIMD lanes breaks this |
| M4 | BlockCode.decode_encode, encode_lt | The packer checks exponent <= top and the width for every block |

These prove the ideas. They do not prove any kernel: none exists yet.

## Prior art (found by search 2026-12-22)
- M1: CSV-Decode (arXiv 2511.21702) and certhead (PyPI) already do certified heads. certhead reports a 2-bit first stage pruned nothing, which fits our 3-bit result.
- M2: drafter-invariant speculative decoding with shared Gumbel noise (arXiv 2408.07978).
- M4: DFloat11 (2504.11651), Unweight (Cloudflare), NyoomFloat12 (NeurIPS 2026). No Metal version found.
- Bit-exactness: Certunda (arXiv 2612.12468) specifies each stored bf16 as the exact result rounded once, certifies the fast result, and recomputes the 2-8% it cannot certify. Its cost in small-batch decode is 1.6-2.2x the same kernel uncertified, on GPUs, not on Metal.
