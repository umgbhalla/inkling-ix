# rotation (H1): is the pass-2 B3 rotation universal?

Lens owner: grug-loop/rotation. Inputs: 7 traces (Instruct, CPU ref): test16 (no BOS), t6_test16bos, t1_prose64 (T=62), t2_code64, t3_chat64, t4_num64 (T=64 each), t5_rep64 (T=39). No new model runs, no GPU. Scripts: `findings/rotation.py` (all metrics, writes `findings/rotation.json` with per-token rows), `findings/rotation_pertoken.py` (position bins, partial correlations, rep dump). All numbers [M] unless tagged. Stats are over non-sink tokens.

## Method
- States (exact identities re-checked: B3^2 == 42.partial_in, max diff 0): B3^p = (17+12p).partial_out, B2^p = (11+12p).partial_out.
- Sinks: token 0 always, plus any token with rms(B3^0) > 2x the text median. Found: BOS (all BOS texts, 2.1-2.6x), "The" in test16, chat template tokens 1-2 (<|message_user|>, <|content_text|>, 2.3-2.5x), and code token 50 " <" (2.14x). The sinks also rotate (cos12 0.06-0.30), so excluding them does not create the effect.
- Per token: cos(B3^0,B3^1) = c01, cos(B3^1,B3^2) = c12. Also the same cosines after removing the token mean (centred) and after dropping B3^0's top-3 dims. Plus the norm of the step d12 over d01.
- Massive dims: top-3 dims by mean|x| over non-sink tokens; share = their fraction of the squared norm.
- Coda read: AttnRes softmax weight on B3^2 at L18-23 (attn query; at L18, B3^2 is the current partial P) and on the MLP query; the output query weight. Same ar_w as loop-states_analyse.py.
- Oscillation: per-token cos(d01,d12) for B2 and B3. Its sign is the test.
- Per-token NLL of the true next token from y (full unembed, softcap 30). Spearman correlations, with a partial correlation that controls for log position.

## Numbers per text (medians over non-sink tokens)
| text | n | c01 | c12 med [min,max] | frac c12<0.4 | c12 centred | c12 w/o 3 massive dims | |d12|/|d01| | top-3 share B3^0 / B3^1 / B3^2 | B3^2 top dims |
|---|---|---|---|---|---|---|---|---|---|
| test16 (no BOS) | 15 | 0.933 | 0.241 [0.18,0.38] | 1.00 | 0.54 | 0.54 | 3.04 | 0.78 / 0.69 / 0.095 | 924/940/548 |
| t6 test16+BOS | 15 | 0.934 | 0.236 [0.16,0.37] | 1.00 | 0.52 | 0.55 | 3.05 | 0.76 / 0.68 / 0.103 | 924/548/940 |
| t1 prose | 61 | 0.935 | 0.109 [-0.02,0.36] | 1.00 | 0.56 | 0.50 | 3.49 | 0.77 / 0.68 / 0.105 | 924/2230/548 |
| t2 code | 62 | 0.939 | 0.171 [-0.13,0.52] | 0.95 | 0.51 | 0.47 | 3.48 | 0.77 / 0.67 / 0.097 | 1943/2230/548 |
| t3 chat | 61 | 0.930 | 0.100 [-0.03,0.44] | 0.98 | 0.45 | 0.40 | 3.51 | 0.76 / 0.66 / 0.099 | 924/548/2027 |
| t4 numbers | 63 | 0.946 | 0.125 [-0.06,0.36] | 1.00 | 0.45 | 0.47 | 3.80 | 0.80 / 0.72 / 0.159 | 1943/924/2230 |
| t5 repetition | 38 | 0.925 | 0.182 [-0.07,0.39] | 1.00 | 0.46 | 0.50 | 3.01 | 0.79 / 0.69 / 0.110 | 924/548/2027 |

B3^0 and B3^1 top-3 dims are {2027, 2230, 378} on every text. B3^2's energy in those same 3 dims: median 0.026-0.050, max 0.16. Per-token top-3 share of B3^2 is at most 0.15-0.35; numbers and code reach the highest values, through dim 1943, B1's massive dim.

### Coda read of B3^2 (median attn weight, [min over tokens]; MLP median)
| text | L18 | L19 | L20 | L21 | L22 | L23 | MLP L18-23 | output query on B3^2 |
|---|---|---|---|---|---|---|---|---|
| test16 | 0.49 | 0.27 | 0.46 | 0.57 | 0.49 | 0.83 [0.75] | 0.14-0.21 | 0.10 |
| t6 | 0.49 | 0.31 | 0.48 | 0.58 | 0.49 | 0.80 [0.69] | 0.14-0.22 | 0.09 |
| prose | 0.49 | 0.29 | 0.45 | 0.57 | 0.51 | 0.81 [0.17] | 0.14-0.23 | 0.11 |
| code | 0.52 | 0.39 | 0.46 | 0.47 | 0.48 | 0.73 [0.05] | 0.18-0.25 | 0.10 |
| chat | 0.50 | 0.30 | 0.46 | 0.55 | 0.52 | 0.82 [0.21] | 0.16-0.25 | 0.14 |
| numbers | 0.50 | 0.37 | 0.44 | 0.44 | 0.41 | 0.67 [0.16] | 0.17-0.25 | 0.08 |
| rep | 0.52 | 0.34 | 0.47 | 0.59 | 0.51 | 0.78 [0.64] | 0.14-0.23 | 0.10 |
Output-query mix [x0,B1,B2^2,B3^2,B4] is about [0.03-0.04, 0.015, 0.01, 0.08-0.14, 0.79-0.85] on all texts. B2^2 is almost never read by the coda.

### Oscillation (sign of the step cosines)
| text | B2 c01 / c12 | B2 cos(d01,d12) med [p10,p90] | frac neg | B2 step ratio | B3 cos(d01,d12) med, frac neg |
|---|---|---|---|---|---|
| test16 | 0.87/0.86 | -0.23 [-0.69,-0.02] | 0.93 | 1.05 | +0.01, 0.47 |
| t6 | 0.87/0.88 | -0.19 [-0.63,-0.03] | 0.93 | 1.01 | -0.02, 0.53 |
| prose | 0.87/0.89 | -0.15 [-0.61,+0.08] | 0.82 | 0.90 | -0.13, 0.75 |
| code | 0.85/0.89 | -0.14 [-0.41,+0.04] | 0.79 | 0.76 | +0.16, 0.26 |
| chat | 0.88/0.88 | -0.08 [-0.33,+0.13] | 0.70 | 0.92 | +0.01, 0.48 |
| numbers | 0.87/0.90 | -0.21 [-0.49,-0.01] | 0.92 | 0.89 | +0.07, 0.44 |
| rep | 0.79/0.86 | -0.24 [-0.49,-0.08] | 0.97 | 0.95 | -0.09, 0.55 |
B2's steps anti-correlate on 70-97% of tokens, but only weakly (median -0.08 to -0.24). It looks like damped back-and-forth correction, not a clean period-2 flip. B3's step cosine sits near 0 because d12 is about 3.0-3.8x |d01| and points elsewhere: B3 makes one large new move, it does not oscillate.

## What the rotation is (decomposition)
1. **Mostly a common-mode swap.** The token-mean of B3 is almost unchanged from pass 0 to 1 (cos 0.97-0.98). From pass 1 to 2 it is replaced: cos(mean B3^1, mean B3^2) = -0.03 to 0.19. The step d12 points along -B3^1 (median cos 0.61-0.71). It is shared across tokens (mean pairwise cos of d12 0.70-0.82). It is also shared across texts: cos of the text-mean d12 is 0.90-0.99 for all 21 pairs. **So pass 2 subtracts the {2027,2230,378} workspace vector and writes a new one, on every text.**
2. **The token-specific part also turns, but only partly.** After centring, c12 = 0.45-0.56. After dropping the 3 massive dims it is 0.40-0.55, against c01 = 0.73-0.81 on the same footing. Pass 2 therefore also turns the per-token content by about 60 degrees. It is not just the common-mode drop.
3. **The new common mode is less universal than the old one.** The cross-text cos of mean B3^1 is 0.95-0.99, but for mean B3^2 it is only 0.64-0.95. Chat and numbers sit furthest from prose. The export vector carries text- and genre-level content; the workspace vector does not.

## Per-token structure (new, second-order)
- **Rotation deepens with context.** Median c12 by position bin 1-15 / 16-31 / 32-63: prose 0.26/0.12/0.06, code 0.27/0.13/0.13, chat 0.23/0.10/0.08, numbers 0.23/0.10/0.13, rep 0.21/0.15/0.05. The T=16 medians (0.24) are higher only because the texts are short. Spearman(c12, position) is -0.08 to -0.76.
- **Rotation depth tracks confidence.** Spearman(c12, next-token NLL) is +0.28 to +0.82. With log-position held fixed (partial Spearman) it is still +0.21 to +0.36 on test16/prose/code/chat/numbers and +0.69 on rep. Fully orthogonal tokens are the low-loss ones.
- **Repetition is the clean case.** In t5 the span "committee ... long" appears twice. First copy (tok 2-13): c12 median about 0.19, NLL median about 4.1. Second copy (tok 25-36): c12 median about 0.02 (range -0.07 to 0.09), NLL median about 0.9. The copied tokens rotate *more*, all the way to orthogonal. This is the opposite of a "converge on easy tokens" picture (see H2).
- Least-rotated non-sink tokens are structural: code newline/indent (0.52, 0.49, 0.41, the only >0.4 non-sinks in code), the chat end-of-turn template token (0.44), and early tokens 1-4 of each text. Classes otherwise overlap (word 0.10-0.25, punct 0.00-0.25, digit 0.16-0.18).
- The sink effect does not explain it: t6 (BOS) vs test16 (no BOS) is the same text with medians 0.236 vs 0.241.

## Verdict on H1 (cos(B3^1,B3^2) < 0.4 on all texts and all non-sink tokens)
**SUPPORTED (with 4 token exceptions).** 311 of 315 non-sink tokens are below 0.4 [M]. The exceptions are 3 code newline/indent tokens (0.41-0.52) and 1 chat template token (0.44). The other parts are universal on all 7 texts: c01 0.93-0.95; B3^0/1 massive share 0.66-0.80 dropping to 0.10-0.16 in B3^2; |d12|/|d01| 3.0-3.8; coda L18-23 attn weight on B3^2 0.27-0.83 (L23 highest on every text); B2 step cosines negative on 70-97% of tokens. The "export state" story is not distribution-specific. Its depth is token-specific: it grows with context and with prediction confidence.

## Second-order implications
- **A free confidence signal before the coda.** c12 (or the plain dot product B3^1·B3^2) is available after visit 41, 6 visits before the head. It correlates with NLL even with position held fixed. It could gate the drafter's draft length or predict acceptance per token without extra weights [E; needs a test against measured acceptance].
- **Skipping pass 2 is ruled out more strongly.** The coda reads B3^2 at 0.3-0.8 on every genre, and B3^1 is near orthogonal to it, most of all on confident and repeated tokens, which are exactly where a skip would be tried. A coda-from-B3^1 shortcut would be off-distribution on the tokens where it would matter [E].
- **The pass-2 step is low-rank in its mean part.** d12's mean direction is about 0.9-0.99 shared across texts. A fixed "remove workspace vector" term (subtract the projection of B3^1 on a constant u) explains a large share of |d12| [E: cos(d12,-B3^1) 0.61-0.71 suggests about 40-50% of its energy]. Useful for compressing pass-to-pass handoffs or for a cheap linear "pass-2 predictor" probe. It is not a replacement for L12-17 p2.
- **Precision.** B3^0/1 (and drafter tap 22) stay dominated by 3 dims on every genre. B3^2 is not, except dim 1943 on numbers and code (per-token share up to 0.35). Per-row scaling is still needed for B3^2/f40 on those genres [E].
- **Batching.** The rotation is per-token and position-local. Nothing here adds cross-request coupling. The universal mean direction means a single shared "export basis" across a batch is plausible [E].

## Caveats
- Short texts (T 16-64), 7 texts, one checkpoint (Instruct), CPU ref (f32 sums, order not pinned). The position trend is confounded with the loss trend; the partial correlation helps, but n is about 60 per text.
- Coda weights are recomputed from traced partials with the same ar_w as loop-states_analyse.py (the RMS-normalized key, q/sqrt(2304)). That agrees with the earlier output-query numbers, but it was not checked against an in-model trace of the weights.
- Per-token NLL is taken from traced y through the bf16 unembed with softcap 30. The text-level means (e.g. prose 2.48) differ from run.py's loss (2.04) because sinks and the last token are excluded and the normalization path may differ slightly. Use them for ranks, not absolute values.
- "Rotation" means a change of direction between the pass-1 and pass-2 block sums. It does not mean an orthogonal map. Norms change too (|B3^2|/|B3^1| 0.85-1.10).
