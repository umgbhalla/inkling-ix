# convergence (H2): per-token pass deltas, adaptive passes, exit-after-pass logit lens

Scripts: `findings/convergence.py TAG...` (per text, writes `convergence_<tag>.json` with a per-token table), `findings/convergence_pool.py` (pools and prints the tables). CPU numpy only, no model rerun. Traces: Instruct checkpoint, t1..t6 plus test16.

## Method
- States: B2^p = 11+12p.partial_out, B3^p = 17+12p.partial_out (B3^2 == 42.partial_in checked, max diff 0 [M]).
- Per token: ratio r_B = |B^2-B^1| / |B^1-B^0| for B2 and B3. Also |B^2-B^1|/|B^1| and cos(B^1,B^2).
- Next-token loss comes from the trace y and the real head: 30*tanh(y U^T/30), log-softmax over 200058 entries. Check: test16 mean loss over positions 0..14 = 2.557 nats, which matches run.py's own 2.557 exactly [M].
- Stats use tokens 1..T-2. This skips token 0 (BOS/sink) and the last token, which has no target. Spearman rho and AUC: "low r predicts below-median loss", 0.5 = no signal.
- Pooled numbers ("POOLED") cover the 5 long texts t1..t5, n=283 tokens, with each text rank-normalised first.
- Exit lens: exit_p = AttnRes(output_query) over [x0, B1, B2^p, B3^p], i.e. the blocks that exist after pass p, then final norm + head. It is compared with the final top-1 (agree), the next token (hit), and KL(final||lens).
- Note: the pilot's lens applied the norm weight to y a second time, because y is already normed. Here the final logits use y directly, so the pilot's test16 numbers (final top-1 8/15, B4 KL 0.71) differ slightly from these (7/15, B4 KL 0.03) [M].
- Token type is a string heuristic: word_start, word_cont, digit, punct, space, special. Chat template tokens did not decode as <|..|> and ended up in "space" (see caveats).

## Numbers per text [M]
| text | T | loss | top1 | med r_B2 | med r_B3 | med cos B2^1,B2^2 | med cos B3^1,B3^2 | rho(r_B2,loss) | rho(r_B3,loss) | rho(cosB3,loss) | AUC low r_B2 -> low loss | AUC final p1 (ceiling) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t1 prose | 62 | 1.90 | 0.48 | 0.91 | 3.48 | 0.889 | 0.109 | +0.20 | -0.25 | +0.31 | 0.61 | 0.83 |
| t2 code | 64 | 0.64 | 0.87 | 0.76 | 3.48 | 0.886 | 0.166 | +0.12 | +0.37 | +0.32 | 0.49 | 1.00 |
| t3 chat | 64 | 2.32 | 0.65 | 0.92 | 3.51 | 0.883 | 0.103 | +0.27 | +0.03 | +0.23 | 0.63 | 0.93 |
| t4 num | 64 | 1.96 | 0.53 | 0.89 | 3.80 | 0.897 | 0.124 | +0.49 | -0.29 | +0.24 | 0.75 | 0.95 |
| t5 rep | 39 | 1.97 | 0.60 | 0.98 | 2.98 | 0.858 | 0.181 | +0.39 | -0.09 | +0.68 | 0.74 | 1.00 |
| t6 test16+BOS | 16 | 2.35 | 0.57 | 1.01 | 3.02 | 0.883 | 0.257 | -0.18 | +0.07 | -0.04 | 0.33 | 0.94 |
| test16 | 16 | 2.08 | 0.50 | 1.06 | 3.01 | 0.858 | 0.245 | -0.08 | +0.27 | -0.10 | 0.45 | 0.92 |
| POOLED t1-t5 | 283 | | | 0.89 (p10 0.63, p90 1.28) | 3.51 (p10 2.64, p90 4.28) | | | +0.27 | -0.05 | +0.33 | 0.63 | |

- B3 never contracts: r_B3 < 1 on 1.4% of tokens; r_B3 is 3.0-3.8 on every text. B2 hovers near 1: r_B2 < 1 on 65% of tokens [M].
- Entropy terciles (low/mid/high final entropy), median r_B2: t1 0.85/0.97/1.06, t4 0.82/0.92/0.99, t5 0.72/1.06/1.10. r_B3 shows no consistent trend [M].
- By token type: there is no strong type effect on r_B3 (3.0-4.1 for all types). Within t2, r_B2 is lowest on word_start and space (0.73) and highest on punct (0.95). In t4, digits have r_B2 0.87 and punct 0.84. The differences are smaller than the spread within a text [M].

## t5 repeated span (14 tokens, " committee approved ... long debate.", 12 position pairs) [M]
| metric | copy 1 | copy 2 | pairs where copy 2 is lower |
|---|---|---|---|
| next-token loss (mean) | 1.95 | 0.16 | |
| r_B2 (median) | 1.16 | 0.71 | 12/12 |
| r_B3 (median) | 2.87 | 2.86 | 8/12 |
| \|dB3_12\|/\|B3^1\| | 1.17 | 1.39 | 0/12 (copy 2 always larger) |
| cos(B3^1,B3^2) | 0.191 | 0.017 | 12/12 |
| exit0 / exit1 / exit2 agree with final | 0.08 / 0.17 / 0.33 | 0.33 / 0.50 / 0.50 | |

On the easy copy, B2 contracts. B3 rotates further in pass 2 than on the first copy, not less. Inside copy 2, r_B2 does not track loss (rho +0.08).

## Exit-after-pass logit lens: agree with final top-1 / next-token hit / median KL [M]
| text | exit0 | exit1 | exit2 | B3^2 alone | f46 (L22 out) | B4 |
|---|---|---|---|---|---|---|
| t1 | 0.15/0.13/4.3 | 0.23/0.18/3.0 | 0.38/0.28/3.8 | 0.27 | 0.83 | 0.90 |
| t2 | 0.27/0.29/3.5 | 0.24/0.26/3.5 | 0.45/0.45/2.9 | 0.34 | 0.90 | 1.00 |
| t3 | 0.13/0.10/5.8 | 0.21/0.15/5.1 | 0.26/0.15/7.6 | 0.16 | 0.76 | 0.87 |
| t4 | 0.21/0.18/3.1 | 0.24/0.21/2.8 | 0.44/0.27/1.8 | 0.32 | 0.82 | 0.97 |
| t5 | 0.22/0.14/4.9 | 0.35/0.27/3.2 | 0.43/0.30/2.9 | 0.38 | 0.86 | 0.95 |
| POOLED t1-t5 | 0.19 | 0.25 | 0.39 | | | |

- Final next-token hit for comparison: t1 0.48, t2 0.87, t3 0.65, t4 0.53, t5 0.60.
- Pooled: P(exit1 agrees | exit0 agrees) = 0.84 and P(exit1 agrees | exit0 does not) = 0.11. P(exit2 agrees | exit1 agrees) = 0.70. 47% of tokens agree at some exit [M].
- Mean loss is 1.12 where exit1 agrees and 1.94 where it does not [M].
- Predicting exit1 agreement, pooled AUC: low r_B2 0.62, low r_B3 0.40 (the wrong direction). Final top-1 prob reaches 0.47-0.73 per text [M].
- The coda adds most of the decodability: B4 alone agrees 0.87-1.00, f46 0.76-0.90, and exits 0.19-0.39.

## Verdict: H2 MIXED (mostly REJECTED as stated)
- B2 part SUPPORTED, weakly. Easy tokens show a smaller B2 step ratio: pooled rho +0.27, AUC 0.63, and 12/12 pairs on the repeated copy (1.16 -> 0.71). That is a real per-token signal, but it is weak. It sits far below the final-confidence ceiling (AUC 0.83-1.00) and fails on the 16-token texts (AUC 0.33-0.45).
- B3 part REJECTED. Pass 2 always rotates B3 (r_B3 about 3-3.8, cos 0.10-0.26, on every text and token type). It rotates more on easy tokens: rho(cosB3, loss) = +0.33 pooled and +0.68 on t5, and copy-2 cos is 0.017 against 0.19. B3 does not converge on easy tokens. It writes the export state harder.
- Adaptive exit: no usable per-token signal comes from pass deltas. The exit-after-pass lens agrees with final top-1 on only 19/25/39% of tokens. The best cheap predictor is "exit0 lens already agrees with exit1" (0.84 precision, covering about 19% of tokens), not r_B.

## Second-order implications
1. Skipping pass 2 per token is not supported by these states. Pass 2 is where B3 is rewritten for the coda (the export story of loop-states). Easy tokens get the largest rewrite, so a fixed-point exit criterion (a small delta) would pick almost no tokens.
2. If adaptive depth is wanted, the candidate gate is B2-side: r_B2 below about 0.7 (p10 0.63) plus exit0/exit1 lens agreement. It would need a trained or tuned exit head (the coda-trained output_query is not one), and it would cover at most about 20% of tokens [E].
3. Batching: pass count cannot cheaply vary per token inside a batch on this evidence. Keep the fixed 3-pass schedule and spend effort on drafting. The coda states f46/B4 already match final top-1 at 0.76-1.0, which supports RedHat-style late taps [M].
4. On the copy (induction) span, B2 contraction tracks "the answer is already known". So r_B2 may serve as a cheap per-token difficulty feature for draft-length control (longer drafts when r_B2 is low) [E]. Not tested against acceptance.

## Caveats
- n is small: 5 texts of 39-64 tokens plus two of 16 tokens, and adjacent tokens are correlated, so treat the AUCs to about +/-0.07 [E].
- The exit lens uses the final output_query, trained only on the coda mix. These agreement rates are lower bounds; a tuned lens could raise them.
- The token-type heuristic is coarse, and the chat template specials landed in "space" (t3 "space" loss 8.5).
- "Easy" here is loss and repeat on the Instruct model. Acceptance-rate easiness for the drafters may differ.
