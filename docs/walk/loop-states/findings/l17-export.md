# l17-export (H7): is the L17 pass-2 visit (visit 41) the single "export" visit?

Script: findings/l17_export.py (read-only on the traces, plus 4 attention weights per layer to rebuild rel-bias, sink and gate; no model run, no GPU). Outputs: findings/l17_export_<tag>.json.
Traces: test16 (no BOS), t6_test16bos (16 tokens), t1_prose64 (T=62), t2_code64 (64), t3_chat64 (64), t4_num64 (64), t5_rep64 (39). All Instruct checkpoint, CPU ref. Token 0 (BOS or sink) is excluded everywhere. Statistic: the median over tokens unless marked. All numbers are [M] unless tagged.
Notation: c = A+F is the visit's write. "input" = partial_in. ratio = |c|/|partial_in|. Visits: L17 = 17/29/41 (p0/p1/p2), L11 = 11/23/35, L16 = 16/28/40, L23 = 47. Boundary visits (L6, L12, L18) start a new partial, so their cos and ratio are not comparable and are left out.
Check: the attention rebuilt from q, k, v plus the recomputed bias, sink and gate matches the traced 'attn' with max rel err 1.5e-3 to 3.4e-3 (bf16 level) on all 11 checked visits in all 7 traces [M].

## 1. Write vs input (cos, ratio) per text
| text | L17 cos p0/p1/p2 | L17 ratio p0/p1/p2 | L11 cos p0/p1/p2 | L16 cos p2 | L23 cos / ratio |
|---|---|---|---|---|---|
| test16 | 0.66 / 0.71 / **0.11** | 1.47 / 0.96 / 0.76 | 0.54 / 0.47 / 0.31 | 0.39 | 0.49 / 0.50 |
| t6 bos | 0.66 / 0.70 / **0.08** | 1.35 / 1.01 / 0.80 | 0.52 / 0.46 / 0.33 | 0.39 | 0.57 / 0.71 |
| prose | 0.69 / 0.72 / **0.03** | 1.29 / 0.92 / 0.97 | 0.50 / 0.46 / 0.28 | 0.38 | 0.32 / 0.40 |
| code | 0.63 / 0.67 / **0.11** | 1.56 / 1.15 / 1.33 | 0.43 / 0.41 / 0.31 | 0.38 | 0.47 / 1.00 |
| chat | 0.70 / 0.71 / **0.06** | 1.25 / 0.90 / 1.16 | 0.49 / 0.41 / 0.26 | 0.39 | 0.31 / 0.52 |
| num | 0.69 / 0.73 / **0.06** | 1.53 / 1.13 / 1.22 | 0.47 / 0.44 / 0.34 | 0.45 | 0.63 / 1.00 |
| rep | 0.68 / 0.69 / **0.04** | 1.47 / 1.08 / 0.88 | 0.48 / 0.46 / 0.29 | 0.40 | 0.61 / 0.59 |
- Over all 7 traces and 45 non-boundary visits, visit 41 is the only one whose write is about orthogonal to its input: cos 0.03..0.11. Next lowest: L21 (visit 45) 0.16..0.43, L11 p2 (35) 0.26..0.34, L22 0.30..0.50, L23 0.31..0.63. Every other core visit falls in 0.36..0.81.
- Per token at visit 41: 87-98% of tokens have |cos| < 0.2. The 10-90% range is -0.10..0.20. Ratio 10-90%: 0.67..1.71. It is a full-size write (0.76-1.33x its input), not a small nudge.
- Both halves are orthogonal: cos(A, in) -0.08..0.05, cos(F, in) 0.07..0.17. The MoE does most of it: |F|/|in| 0.51..1.09 vs |A|/|in| 0.32..0.50.
- **Sign flip:** cos(c_L17p1, c_L17p2) = -0.36..-0.55 on all texts, and cos(c_p0, c_p2) about the same. L17 p0/p1 write along the massive dims: B3 top-3 dim share goes from 0.39-0.46 after L16 to 0.65-0.80 after L17. L17 p2 writes against them: its projection on tap 40's massive dims is -0.42..-1.00 of tap 40's own component (-1 = cancelled in full). Its top energy dims are still 2027/2230, but with the opposite sign. B3^2 top-3 share is 0.10-0.16.
- L17 p2 supplies 33-58% of B3^2's energy (median |c41|^2/|B3^2|^2), and cos(c41, B3^2) = 0.66.

## 2. Where the pass-1 -> pass-2 rotation happens (same-layer partial_out, cos p1 vs p2)
| text | L12 | L13 | L14 | L15 | L16 | **L17** |
|---|---|---|---|---|---|---|
| prose | 0.90 | 0.89 | 0.89 | 0.86 | 0.75 | **0.11** |
| code | 0.89 | 0.88 | 0.87 | 0.86 | 0.79 | **0.17** |
| chat | 0.86 | 0.85 | 0.85 | 0.83 | 0.72 | **0.10** |
| num | 0.89 | 0.87 | 0.85 | 0.84 | 0.75 | **0.13** |
| rep | 0.83 | 0.80 | 0.81 | 0.80 | 0.74 | **0.18** |
(test16 and t6 agree: 0.75-0.76 at L16, 0.24 at L17.) L16 p2 is a small first step: it drops the top-3 share to 0.18-0.30 and its write has cos 0.38-0.45 to its input. The rotation itself happens almost entirely in one visit.

## 3. Experts (128 experts, top-8; random overlap = 0.5/8 [S config])
| text | L17 ov p0-p1 / p1-p2 / p0-p2 | gamma-wtd ov p1-p2 | tokens with p1-p2 ov <= 2 | other core layers' mean ov p1-p2 | L11 ov p1-p2 | L16 ov p1-p2 |
|---|---|---|---|---|---|---|
| test16 | 2.87 / **1.93** / 1.33 | 0.20 | 73% | 4.85 | 4.00 | 4.80 |
| t6 bos | 3.00 / **2.20** / 1.47 | 0.23 | 67% | 4.67 | 4.00 | 4.80 |
| prose | 3.26 / **1.90** / 1.49 | 0.21 | 75% | 4.60 | 4.98 | 4.31 |
| code | 4.13 / **2.54** / 2.14 | 0.30 | 43% | 5.25 | 5.94 | 4.91 |
| chat | 2.81 / **1.67** / 1.11 | 0.17 | 83% | 4.74 | 5.21 | 3.79 |
| num | 3.76 / **2.62** / 1.68 | 0.30 | 41% | 5.15 | 5.19 | 4.59 |
| rep | 3.08 / **1.82** / 1.26 | 0.22 | 79% | 4.47 | 4.42 | 4.61 |
- L17 p2 shares 1.7-2.6 of 8 experts with L17 p1 and 1.1-2.1 with p0. Every other core layer shares 3.3-5.9. It is the only core visit that changes expert set.
- **Hub vs spread:** at L17 p0/p1, two different tokens share 3.7-6.7 of 8 experts (cross-token overlap). Every other core layer is at 1.0-3.9, and L17 p2 is at 1.1-2.6. Distinct experts used at L17 p0/p1/p2 on the 64-token texts: prose 31/38/65, code 54/59/90, chat 37/40/82, num 40/55/70. Other core layers: 43-95. So L17 p0/p1 is a token-independent "massive-dim writer" hub of experts, and L17 p2 is a token-specific spread. The router input changes less than the picks do: cos(moe_x p1, p2) 0.73-0.74 (test16/t6), while other layers sit at 0.78-0.87 with overlap 4-5.

## 4. Attention and KV across passes
- Attention pattern of L17: JS(p1,p2) 0.06-0.11 nats per row and head. L11 is 0.09-0.14 and L16 0.045-0.08. For scale, L16 p2 vs L17 p2 (different layers) is 0.23-0.34. Argmax agreement p1/p2 is 0.48-0.59. **L17 p2 looks where L17 p1 looks.** The export is not an attention-routing change.
- Entropy, token-0 mass and sink keep of L17 hardly move by pass (prose: H 2.17/2.30/2.09, m0 0.22/0.19/0.28, keep 0.53/0.53/0.48). L17 is a heavily sink-gated global layer (keep 0.48-0.78 vs 0.82-0.93 at L11/L16). L23 is gated even harder: keep 0.22-0.48, so most of L23's attention output is switched off by its sink.
- KV cos pass 1 vs pass 2: at L17, k 0.94-0.97 (the highest of the core), v 0.78-0.87, q 0.87-0.91. Over all 12 core layers, the minimum k cos is 0.81-0.89 and the minimum v cos is 0.74-0.85. From p0 to p2 at L17: k 0.89-0.93, v 0.72-0.83.

## 5. Verdict on H7: **SUPPORTED** (with one refinement)
Prediction: cos < 0.2 on every text, and expert overlap with p1 < 3/8. Measured: cos 0.03-0.11 and overlap 1.67-2.62 on 7/7 traces. No other visit meets either test. Refinement: it is the single export visit on the write side (MoE plus attention-value content). Its attention pattern and K are shared with p1. L16 p2 makes a small first step (L16 cos p1/p2 0.72-0.79 vs 0.83-0.90 for L12-15). L11 p2 is mildly different (cos 0.26-0.34) but routes normally (overlap 4.0-5.9). L23 is an ordinary residual write (cos 0.31-0.63) behind a heavily gated attention.
Mechanism: L17 p0/p1 use a shared expert hub to write the massive dims into B3. B3 is what the bank hands to the next pass, and the q/mlp controllers read mostly B3. L17 p2 switches experts, subtracts the massive dims (40-100% of tap 40's component) and writes a token-specific vector, which is 33-58% of B3^2's energy and is what the coda reads.

## 6. Second-order implications
1. **Pass skipping.** Pass 2 cannot be dropped: the coda's main loop input, B3^2, is made by its last visit. But pass-2 states at L6-L16 sit at cos 0.72-0.96 to pass 1 [M]. A cheap candidate is "pass 2 = pass-1 states for L6-L15 plus a real L16-L17 p2" (2 of 12 visits) [E]. That cuts about 10/48 visits. It needs a logit-level ablation, because tap 40 vs L16 p1 is only cos 0.72-0.79 [M]. Pass 1 changes B3 little (L17 out cos p0/p1 0.93), so "p0 then p2" (skip p1) is the other ablation to run [E].
2. **KV sharing across passes.** K is the best candidate: L17 k cos 0.94-0.97 and the attention patterns match (JS 0.06-0.11). V is not: 0.78-0.87 at L17, down to 0.74 elsewhere. With l2-clipped k, cos 0.95 means about 32% relative error [E, sqrt(2-2cos)]. A K-only share of p1 for p2 (keep V per pass) saves 1/2 of one pass's KV, plus the k projection/conv work. It must be checked end to end [E]. The cross-pass KV ring cost [S refmath §7] could drop from 3x to about 2x for K.
3. **Drafter tap placement.** Tap 40 (incoai) is the state before the export: it misses 33-58% of B3^2's energy and still carries 0.18-0.30 top-3 massive share [M]. RedHat's taps 40 and 41 bracket exactly this one visit, so its fc sees c41 = tap41 - tap40 for free. If a single tap must be chosen, 41 (B3^2) beats 40 for coda-facing features. For int8 drafter rings, tap 41 is easier to quantise (top-3 share 0.10-0.16 vs 0.65-0.80 for B3^1) [M; per-tensor-int8 effect E].
4. **MoE scheduling / batching.** L17 p0/p1 route most tokens to the same few experts (cross-token overlap 3.7-6.7 of 8). Those two visits have the best expert-weight reuse in the core under batching; L17 p2 has the worst (up to 90 distinct experts in 64 tokens). For expert-parallel clusters, L17 p0/p1 are hot-spot visits (load imbalance), and L17 p2 is the even, all-to-all-heavy one [E].
5. **Exactness / kernel tests.** Visit 41 is a full-size write that cancels the massive dims. Its output has much smaller top-dim energy than its input, so errors there are amplified relative to B3^2 [E]. Visit 41 is a good place for a tight check vector.

## Caveats
- n=7 short texts, one checkpoint, CPU reference (sum order not pinned). T=16 for 2 traces. Medians hide per-token tails; 10-90% ranges are given for visit 41.
- No ablation was run: the pass-skip and KV-share claims are predictions [E] until a logit/KL test runs.
- The attention metrics are rebuilt (bias, sink and gate recomputed from the traced in_q). This is verified against the traced attn to about 3e-3 rel.
- Expert "hub" is read from ids only. No per-expert identity analysis (which experts; whether the hub experts are bias-driven) was done.
