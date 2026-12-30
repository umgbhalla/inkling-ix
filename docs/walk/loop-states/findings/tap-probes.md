# tap-probes (H4): how much next-k-token information each hidden state carries, measured with linear probes

Lens H4 from pilot.md. Question: which states carry information about tokens t+1..t+4 that is not already in y? Answering this ranks the drafter taps without training a drafter.
Traces: t1_prose64, t2_code64, t3_chat64, t4_num64, t5_rep64, t6_test16bos (Instruct, all BOS). test16 was left out because it is the same text as t6 and would leak across folds.
Positions: t = 1..T-5, with the BOS position dropped and the same t used for every k. That gives 57/59/59/59/34/11 = **279 test positions** [M]. CPU only, numpy, nice -n 19.

## Method
- **Target.** The unembed row of token t+k (model.llm.unembed.weight, bf16), scaled to unit length.
- **Ranking.** Predictions are ranked by cosine against a candidate set: every corpus token plus 16384 random vocab rows, **16537 rows in all** [M]. Metrics are MRR, top-1, top-5 and median rank, pooled over positions. The mean over texts is also reported.
- **"ccos".** Cosine after removing the shared direction of the unembed rows. The plain cosine is dominated by that direction: predicting the train mean target already scores 0.27-0.36.
- **Ceiling.** The real head (logits of y over the full 200058 vocab), k=1 top-1 per text: prose 0.456, code 0.864, chat 0.644, num 0.542, rep 0.559, t6 0.636 [M]. Pooled MRR is 0.61-0.90.
- **States.** x0 = 00.partial_in; tap4 = 04.partial_out (the incoai tap, = input of L5); B1 = 05.out; B2^p = (11+12p).out; tap22; B3^p = (17+12p).out (B3^2 = 41.out, the RedHat tap); tap40; f46; B4 = 47.out; y.
  nx = the normed embedding of the true token t+1. This is the drafter's anchor: in DFlash the target's own next token is known when drafting t+2..
- **Probe families.** All are leave-one-text-out (6 folds). λ is picked by nested leave-one-text-out on the training texts only.
  - Round 1 (tap_probes.py): dense ridge (dual / kernel form), z-scored or global-scaled, λ picked by cosine. The zero-shot "lens" (state x norm.weight, cosine-ranked) is the baseline.
  - Round 2 (tap_probes2.py): dense ridge with λ picked by MRR on a small candidate set (corpus + 2048 random). Families: P|S = S alone; A|S = [y, nx, S]; A|- = [y, nx].
  - Round 3 (tap_probes3.py): D = per-dimension (diagonal) ridge, P = Σ_s diag(w_s) S_s, with no intercept. It has 2304 x parts parameters, so it cannot memorise token identities and does transfer to unseen tokens. Families: Dy|S = [y, S]; Dyn|S = [y, nx, S]. Also L|S = y-lens plus a ridge correction from S, where λ=∞ (no correction) is allowed.
  - Round 4 (tap_probes4.py): an early-start test. N|nx+S = anchor plus a pre-y tap, with no y.
- **Paired tests.** Each test reports ΔMRR on the same positions, a 95% CI from a text-cluster bootstrap (texts resampled; the position bootstrap is in the *_out.txt files), and how many of the 6 held-out texts improved.

## Numbers [M]
### Zero-shot decodability (lens, mean over texts, k=1 MRR; the mean-target predictor scores 0.095)
| state | x0 | tap4 | B1 | B2^0 | tap22 | B2^1 | B2^2 | B3^0 | B3^1 | **tap40** | B3^2 | f46 | B4 | y |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k=1 MRR | 0.092 | 0.123 | 0.136 | 0.106 | 0.099 | 0.077 | 0.110 | 0.247 | 0.323 | **0.428** | 0.361 | 0.754 | 0.770 | 0.768 |
| k=2 MRR | 0.011 | 0.091 | 0.061 | 0.110 | 0.103 | 0.091 | 0.068 | 0.112 | 0.117 | 0.133 | 0.050 | 0.148 | 0.146 | 0.141 |

- The B3 path becomes readable pass by pass: 0.247 -> 0.323 -> 0.361. tap40 (the input of L17 p2) is **more** readable than B3^2 (its output): 0.428 vs 0.361.
  The rewrite at L17 p2 turns the state away from the unembed directions, consistent with the "export state" rotation (pilot, loop-states).
- At k=2 the lens on B3^2 falls to 0.050, below the mean predictor. Its k=1 readability does not carry to t+2.
- B2^p and tap22 score at the mean-predictor level at every k. As a linear token readout they are "workspace" with no token information.

### Dense ridge, pooled over 279 positions (round 2, MRR)
| k | P\|mean | P\|y | P\|nx | P\|tap4 | P\|x0 | P\|tap40 | P\|B3^2 | P\|f46 | A\|- (y+nx) | best A\|S (Δ vs A\|-) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.087 | 0.283 | 0.377 | 0.147 | 0.164 | 0.207 | 0.232 | 0.272 | 0.373 | B4 +0.002 (ns); every other S is negative, all 0/6-1/6 texts |
| 2 | 0.088 | 0.115 | 0.165 | 0.117 | 0.080 | 0.147 | 0.149 | 0.121 | 0.153 | tap4 +0.004, B1 +0.003 (ns); none significant |
| 3 | 0.087 | 0.099 | 0.080 | 0.102 | 0.107 | 0.116 | 0.114 | 0.118 | 0.091 | **rh set +0.028 [+0.000,+0.053] 4/6; tap40 +0.023 [+0.004,+0.041] 5/6**; inc set +0.021 [-0.004,+0.050] |
| 4 | 0.093 | 0.102 | 0.147 | 0.100 | 0.104 | 0.096 | 0.112 | 0.098 | 0.133 | none: every S is ≤ 0, several significantly negative (B2^0/B2^2 -0.026) |

- **Without y**, at k=2: tap40 beats y by +0.032 [+0.012,+0.052] (5/6 texts) and B3^2 beats y by +0.034 [+0.015,+0.050] (5/6). Both CIs exclude 0.
  At k=1 every state loses to y: tap40 -0.076, B3^2 -0.051, f46 -0.011 (ns).
- **With y and the anchor**, no state adds significantly at k=2. At k=3 there is a small gain from tap40 and the RedHat set. At k=4 nothing adds.
- The method is sample-limited: P|nx at k=1 scores MRR 0.377 even though nx *is* the target token's embedding. With about 220 training positions, a dense 2304->2304 map cannot learn embed->unembed for tokens absent from training.
  The dense y probe (0.283) is far below the zero-shot y lens (0.782). Dense numbers are lower bounds on information content.

### Diagonal probes (round 3, pooled MRR; these transfer to unseen tokens)
- k=1: D|y 0.549, D|B4 0.494, D|f46 0.459, D|B3^2 0.151, D|tap40 0.144, every other state ≤0.094. x0 scores 0.038; it has no diagonal relation to the unembed.
  Adding any state to y lowers k=1 by -0.073 to -0.142 (0/6 texts improved): more parameters and no new information.
- k=2: Dy|- 0.071. The largest gains are Dy|tap22 +0.019 [-0.008,+0.042] 4/6, Dy|inc[4,22,40] +0.019 [-0.009,+0.040], Dy|B3^2 +0.013, Dyn|tap22 +0.020, Dyn|rh +0.015. **None is significant.** tap40 scores -0.011 and f46 -0.014.
- k=3: Dyn|tap4 +0.017 [+0.001,+0.035] 5/6 (borderline); Dyn|inc +0.014 [-0.005,+0.033] 5/6. k=4: everything ≤0, and tap40/f46/B3^1 are significantly negative.
- L|S (y-lens plus a ridge correction): at k=1, nested CV chose **λ=∞ (no correction) in 36/36 folds** for x0, tap4, tap22, tap40, B3^2, f46, B4, y and both drafter sets. No state linearly improves the model's own readout of t+1.
  At k=2 it is L|- 0.134; L|B3^2 +0.002 and L|tap40 -0.002 (ns).

### Early start: the anchor plus a pre-y tap, without y (round 4, dense)
| k | N\|nx | N\|nx+y | N\|nx+tap40 | N\|nx+B3^2 | Δ (nx+tap40) - (nx+y) |
|---|---|---|---|---|---|
| 2 | 0.165 | 0.153 | 0.150 | 0.158 | -0.004 [-0.041,+0.031] 2/6 |
| 3 | 0.080 | 0.091 | **0.117** | 0.108 | **+0.026 [+0.008,+0.041] 4/6**; tap40 vs nx alone +0.037 [+0.026,+0.049] **6/6** |
| 4 | 0.147 | 0.133 | 0.133 | 0.133 | -0.000 |

For k≥2, once the anchor token is known, y adds nothing linear that tap40 does not also give. tap40 is the only state whose k=3 gain survives in every probe family that has no diagonal limit.

### Copy span (t5_rep, second-copy positions n=9 of 34; small sample)
- y carries the copy target.
  - Lens at k=1: MRR 0.889 on second-copy positions vs 0.635 on the first copy.
  - D|y on second vs first copy: k=2 0.144 vs 0.048, k=3 0.165 vs 0.084, k=4 0.172 vs 0.099.
- Adding taps *hurts* the copy positions. For Dyn at k=2: B3^2 0.077, inc 0.047, tap4 0.038, against Dyn|- 0.144. Induction information is readable from y, not from the taps, at least under transferable linear maps.

## Verdict on H4 ("tap40 and B3^2 carry most of the k≥2 information; tap4 carries near zero beyond x0"): **MIXED**
- SUPPORTED, alone: among states other than y, tap40 and B3^2 are the most informative for k=2. In dense probes they beat y by about +0.03 MRR (5/6 texts, CIs exclude 0). tap40 is the most readable pre-coda state at k=1 (lens 0.428).
- REJECTED, beyond y: with y and the anchor in the probe, no state adds significantly at k=2 or k=4.
  Only k=3 shows a small gain: tap40 +0.023, RedHat set +0.028, and in the diagonal probe tap4 +0.017. The effect is about 2-3% of MRR and about 25% relative to the k=3 baseline of 0.09.
- REJECTED, tap4: tap4 is not "near zero beyond x0". At k=2 it scores 0.117 against x0 0.080 (dense), and at k=3 tap4 is the only significant diagonal addition. It carries local-context information that x0 lacks. It still adds nothing at k=1.
- f46 and B4 are linearly redundant with y at every k: f46 ≈ y in the lens, and Dy|f46 ≤ 0 at all k.

## Second-order implications
1. **The ranking of linear information.** For t+1: y ≈ B4 ≈ f46 >> tap40 > B3^2 > B3^1 > B3^0 >> tap4 ≈ B1 > x0 ≈ B2^* ≈ tap22 ≈ mean.
   For t+3 beyond y plus the anchor, only tap40 and the RedHat or incoai sets show a sign, and it is weak.
   If acceptance follows linear readability, RedHat's extra late taps (40, 41, 46) explain its edge (4.61 vs 4.18 tok/check [M drafter-taps]) better than incoai's tap22 does. tap22 is the weakest state in every family at k=1-2 [E].
2. **f46 is the obvious candidate to compress or drop for batching.** It is redundant with y in every probe [M]. Dropping it removes 2304 floats per token from the RedHat ring (1/5 of the fc input, about 5.3 M MAC/token [E]). This must be confirmed by acceptance, not by probes.
3. **Early-start drafter.** With the anchor known, tap40 (computed after 41 of 48 visits) matches y for k=2 and k=4 and beats it at k=3 [M, linear probe].
   A drafter built on taps ≤ v40 plus the anchor could start drafting while L17p2 and the coda (7 visits, about 15% of the visits) are still running [E]. drafter-taps listed this as an idea; this is the first evidence for it.
   The caveat: the drafter still needs t+1 itself, which only y gives (tap40 lens k=1 0.43 vs y 0.78).
4. **L17 p2 lowers readability.** Readability drops from tap40 (0.428) to B3^2 (0.361) at k=1, and from 0.133 to 0.050 at k=2. The export rewrite trades unembed readability for something the coda reads. B3^2 is less useful to a linear reader than its own input.
   This is evidence that RedHat bracketing visit 41 with both taps gives it the *delta*, not two copies of the same thing.
5. **Workspace states (B2^p, tap22) are linearly blank about tokens.** They score at mean-predictor level in every family. Whatever they hold (routing and bank content, massive dims) is not a token prediction. Compressing them for pipeline hand-off cannot be judged by token probes.
6. **The anchor matters as much as any tap.** P|nx at k=2 (0.165) beats every single state, y included (0.115). In the RedHat drafter, x0 adds nothing once the anchor embedding is in the queries (A|x0 -0.027 at k=2, CI excludes 0).

## Caveats
- n is small: 279 test positions and about 220 training positions per fold, over 6 texts (one of them 11 positions). A dense ridge cannot learn token identity for unseen tokens (the P|nx ceiling).
  Diagonal probes transfer but are weak. Effects under about 0.02 MRR are inside the noise. Decisive ranking needs about 10^4 positions [E]: about 160 more 64-token CPU runs at about 200 s each [M t1 log 204 s], or GPU engine dumps.
- Linear and per-position only. The drafters read taps as k/v context over **all** past positions through attention, with nonlinear layers. A tap can be useless to a per-position linear readout and still be valuable as context. This measures readability, not drafter value. Acceptance tests decide.
- Ranks are among 16537 candidates (all corpus tokens plus 16384 random), not the full 200k vocab. Absolute MRR is therefore optimistic. Comparisons between probes are fair because every probe uses the same set.
- The lens uses cosine ranking against normalised unembed rows, not the real tanh-capped logits. The real-head ceiling above is given separately.
- Round 1 picked λ by cosine. That favours the mean-target pull and is why dense probes look flat there; rounds 2-4 pick by MRR.
  Round 2's L family had a bug: the λ=∞ branch carried the residual mean. It is superseded by round 3 (fixed). The round-2 L rows in tap_probes2_out.txt are invalid; the P and A rows are fine.

## Files
docs/walk/loop-states/findings/: tap_probes.py (+ tap_probes_summary.py, tap_probes_out.txt, tap_probes.json): round 1. tap_probes2.py / _analyse.py / _out.txt / .json: round 2. tap_probes3.*: round 3. tap_probes4.* (+ tap_probes4_analyse.py): round 4. The JSON files hold per-position ranks for re-analysis.
Runtimes on E-cores: about 35 / 22 / 19 / 3 min [M].
