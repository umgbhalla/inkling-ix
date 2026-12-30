# rank (H8): effective rank of loop states and drafter taps at T=64, and what compression is safe

Script: docs/walk/loop-states/findings/rank.py (numpy, CPU, 2 threads, nice 19; no model runs). Raw numbers: rank_big.json beside it.
Traces: t1_prose64 (N=61), t2_code64 (63), t3_chat64 (63), t4_num64 (63), t5_rep64 (38), t6_test16bos (15). Token 0 (BOS sink) dropped everywhere. Pooled N=303. test16 (no BOS, same text as t6) was used only for the small test run.
States: x0, B1, B2^p, B3^p, B4, y, incoai taps f4/f22/f40, RedHat f46, h_rh = rmsnorm(fc(cat[x0,f40,B3^2,f46,y])) computed with the real RedHat fc.weight and hidden_norm. Also partial_out for each of the 48 visits.

## Method
- Centre over tokens (per text, or pooled). Then: PR = (sum s^2)^2 / sum s^4; r90 and r99 = how many components hold 90% / 99% of the centred energy; top1 share; spectrum slope (log s^2 vs log k, k=2..32); meanShare = share of the uncentred energy that sits in the mean vector.
- Shared subspace across texts: mean cos^2 of the principal angles between the per-text top-k subspaces (k=4/8/16), averaged over the 15 text pairs. A random subspace gives k/2304 (0.0017-0.007).
- Leave-one-text-out (LOTO) compression: fit the mean plus the top-k basis on the other 5 texts, then measure on the held-out text the captured centred energy (capC) and the median per-token relative error of the reconstruction (mean included).
- Functional tests under LOTO rank-k compression: (a) bank messages AR([B2^(p-1),B3^(p-1)]; Mq) for all 12 layers x 4 streams x p=1,2, measured as message rel. error and as the abs. change in the 2-source weight; (b) RedHat context h, with each of the 5 fc parts compressed, or h itself compressed; (c) the head on compressed y: top-1 agreement with the uncompressed y and KL(full || compressed) (softcap 30).
- The small test (test16 + t6, N=15 each) ran first to check the pipeline. Every rank there sat at the N cap (r99 13-14 of 15), so it carries no information beyond that.

## Numbers [M] (per text: PR / r90; pooled: PR / r90 / r99 of N=303)
| state | prose | code | chat | num | rep(38) | t6(15) | pooled PR/r90/r99 | top1 pooled | slope | meanShare |
|---|---|---|---|---|---|---|---|---|---|---|
| x0 | 17/35 | 18/25 | 22/35 | 12/22 | 11/14 | 8/11 | 27/99/150 | 0.16 | -0.69 | 0.29 |
| B1 | 33/39 | 26/35 | 28/38 | 23/31 | 16/19 | 10/11 | 71/145/250 | 0.07 | -0.58 | 0.60 |
| B2^0 | 21/36 | 14/33 | 14/29 | 21/37 | 16/23 | 9/10 | 38/134/263 | 0.10 | -0.85 | 0.54 |
| B2^1 | 23/37 | 18/36 | 12/30 | 24/39 | 15/25 | 8/10 | 44/143/268 | 0.08 | -0.86 | 0.60 |
| B2^2 | 19/33 | 16/33 | 13/28 | 24/38 | 15/23 | 7/9 | 41/130/260 | 0.08 | -0.88 | 0.58 |
| B3^0 | 29/40 | **7**/35 | **7**/30 | 18/35 | 16/25 | 10/11 | **18**/134/262 | 0.20 | -0.87 | **0.83** |
| B3^1 | 25/39 | 23/39 | 22/39 | 22/37 | 15/24 | 10/11 | 52/155/271 | 0.09 | -0.74 | **0.82** |
| B3^2 | 22/38 | 24/39 | 18/37 | 20/32 | 16/24 | 9/10 | 44/143/263 | 0.09 | -0.85 | 0.35 |
| B4 | 11/33 | 10/29 | 11/30 | 7/17 | 11/20 | 6/9 | **12**/90/235 | 0.24 | -1.19 | 0.56 |
| y | 23/37 | 18/37 | 23/39 | 12/24 | 15/22 | 8/10 | 26/129/248 | 0.16 | -0.82 | 0.24 |
| f4 | 32/39 | 25/36 | 26/38 | 21/32 | 17/19 | 10/11 | 73/146/253 | 0.06 | -0.62 | 0.60 |
| f22 | 23/38 | 17/37 | 10/29 | 25/40 | 15/25 | 8/10 | 41/145/269 | 0.09 | -0.89 | 0.70 |
| f40 | 24/37 | 25/38 | 24/38 | 20/33 | 15/23 | 9/10 | 50/146/264 | 0.09 | -0.71 | 0.41 |
| f46 | 23/37 | 18/36 | 11/32 | 14/25 | 15/21 | 8/10 | 29/122/248 | 0.11 | -0.99 | 0.53 |
| h_rh | 30/40 | 32/43 | 30/43 | 22/35 | 19/24 | 10/11 | **73/165/270** | 0.05 | -0.70 | 0.18 |

- Per text, r90 is about 0.55-0.65 N and r99 is about 0.9 N (55-59 of 61-63). The spectrum is a power law with exponent about -0.6 to -1.2: no knee and no plateau. Ranks grow with N (pooled r90 90-165 at N=303), so every per-text number is sample-limited. **The states have no small intrinsic rank at this scale.**
- **B3^0/B3^1 look "rank 1" only because of the mean.** 82-83% of their uncentred energy is the shared mean (the massive dims 2027/2230/378). This is where the pilot's PR 1.3 came from (it was uncentred). Once centred, B3^1 has PR 52 and r90 155, the same as the taps. B3^0 is the exception on code and chat: one direction holds 34-36% of the centred energy (PR 7), while on prose it is spread out (PR 29).
- B3^2 has meanShare 0.35, against 0.82 for B3^1. The pass-2 rotation removes the shared offset, so the export state carries more per-token energy.
- B4 is the lowest-rank state (pooled PR 12, top1 0.24, steepest slope -1.19). The coda partial is the most compressible state, and also the most shared across texts (see below).
- Per-visit pooled PR/r90: the first visit of each block or pass is low-rank: v6 18/104, v18 10/95, v30 11/97, v42 22/99, v47 12/90, and v17 = B3^0 18/134. Visits inside a block rise to PR 40-73 (v3-5 68-73, v12-15 54-62, v24-28 51-60). Partials reset at block borders, so one layer's output (L6, L18) is narrow, and the sum over 5-6 layers is broad.

## Shared subspace across texts [M]
Mean cos^2 of the principal angles at k=8 (random = 0.0035): x0 0.18, B4 0.25, B3^1 0.13, B3^2 0.13, B3^0 0.12, f46 0.12, y 0.12, f40 0.09, B1 0.08, f22 0.08, f4 0.08, B2^2 0.075, h_rh 0.07, B2^0 0.05, B2^1 0.05.
That is 15-70x random but far from shared: the leading directions are mostly specific to the text.
LOTO captured centred energy at k = 8 / 32 / 128 / 256 (median over texts):
- x0 0.28/0.39/0.53/0.65
- B4 0.36/0.44/0.52/0.62
- B3^2 0.15/0.23/0.34/0.54
- f40 0.09/0.16/0.26/0.47
- B1 0.09/0.17/0.29/0.43
- B2^1 0.06/0.12/0.22/0.34
- y 0.14/0.22/0.33/0.40
- **h_rh 0.06/0.12/0.21/0.41**

Median per-token rel. error at k=256: 0.27-0.72; h_rh 0.72, y 0.67, B3^2 0.56.

Cross-state overlap (pooled top-32, mean cos^2): B1~f4 0.67, B2^1~B2^2 0.67, B2^1~f22 0.64, B3^2~f40 0.56, f46~y 0.51, B3^1~f40 0.41, **B3^1~B3^2 0.29** (the rotation again, now as subspaces), everything else 0.01-0.14. Pass 2's B2 lives in pass 1's B2 subspace, but its B3 does not.

## Functional tests (LOTO compression) [M]
- **Bank messages:** median rel. error 0.39 / 0.38 / 0.36 / 0.35 / 0.30 at k = 8 / 32 / 64 / 128 / 256. The p95 is 0.52 at k=8 and 0.40 at k=256. The 2-source weight shifts by 0.015-0.025 at the median but by up to 0.29-0.65 at the worst token. Not safe at any k <= 256.
- **RedHat context h:** compressing each fc part costs 0.93-1.04 rel. error at k = 16..128; compressing h itself costs 0.84-0.89. Not safe.
- **Head on compressed y:** top-1 agreement with the full model is 59 / 65 / 84 / 95 of 303 at k = 16 / 32 / 64 / 128 (19-31%), with KL median 4.8 / 3.9 / 3.1 / 2.3 nats. Not safe.

## Verdict on H8: MIXED
- SUPPORTED: B3^2 and the drafter taps exceed rank 30. Pooled PR is 41-73, r90 122-165 of 303; per text PR is 18-33 and r90 32-40 at N of about 63.
- REJECTED: "B3^0/1 stay near rank 1 plus noise". The rank-1 part is a shared mean vector (82-83% of the energy). The token-varying part of B3^1 is as high-rank as any tap (PR 52), and B3^0 is high-rank on prose and number text (PR 18-29) and lower on code/chat (PR 7).
- No state has a small shared subspace. **Low-rank compression with a fixed basis is unsafe for the drafter ring, the bank handoff, and y.**

## Second-order implications
1. **Drafter ring: compress exactly, not with low rank.** dflash2.context uses the features only through h = rmsnorm(fc(features)), per token [S ref/ixref/dflash2.py:41-45]. So the ring can store h (2304 per token) instead of the concatenated taps: an exact 5x cut for RedHat (11520 -> 2304) and 4x for incoai (9216 -> 2304) [S fc shapes], or 4.8 KB vs 23 KB per token at bf16 [E]. This is cheaper than caching the per-layer drafter k/v (3 x 2 x 1024 = 6144). It is also a batching win: for B sequences x T tokens the ring shrinks 5x. h is itself full rank (pooled PR 73, the highest of all states), so stop there and use bf16/int8 rather than a projection (H6).
2. **Bank pipeline handoff:** keep the full 2 x 2304 per token. Rank 256 still gives 30% message error. The bank enters the next pass only through 48 normalised 2-source mixes; sending B2/rms and B3/rms plus 96 logits is the same size, so there is nothing to gain. Bandwidth savings have to come from dtype, not rank.
3. **Prefix caches of block states: not needed.** The bank and the blocks are position-local, and later tokens see earlier ones only through the per-pass KV and conv caches [S spec/refmath.md section 5, line 225 and line 251]. A prefix cache therefore stores KV/conv only. Storing block states (e.g. a resume point for a mid-model pipeline stage) would need them at full rank.
4. **Mean-offset coding is the one cheap structured saving.** A fixed per-state mean vector (the massive dims) holds 35-83% of the uncentred energy for B1/B2/B3^0,1/f22 (meanShare 0.54-0.83). Subtracting a stored mean before quantising leaves a residual 0.4-0.7x the size in RMS terms [E from meanShare]. Feed this to H6: per-tensor int8 on the residual is much less harmed by massive dims.
5. **Redundancy among the RedHat parts:** f40~B3^2 share 0.56 and f46~y 0.51 of their top-32 subspace, so its 5 parts span about 3 distinct subspaces plus x0. incoai's f4 sits in B1's subspace (0.67) and f22 in B2's (0.64). This is a hint for a cheaper retrained drafter (fewer taps) [E], not a lossless trick.
6. **B4 and x0 are the most text-general states** (LOTO capC 0.36/0.28 at k=8). If a fixed-basis code is wanted anywhere, these are the only candidates, and even there rel. error is 0.50-0.80 at k=8.
7. **Text type changes the shape:** code and chat put one dominant direction in B3^0 (top1 0.34-0.36); number text has the lowest-rank y/B4/f46 (PR 7-14), as expected from repeated digit and format tokens.

## Caveats
- Ranks are sample-limited: N of about 63 per text and 303 pooled, with r99 of about 0.9 N everywhere, so the true rank is at least the number shown. LOTO bases come from at most 288 tokens of 5 texts; a basis fit on 10^5+ tokens would capture more [E], but the slow, nearly linear-in-log-k capture curve and the power-law spectra suggest it would not reach 90% at k << 2304 [E].
- t5_rep64 has 38 usable tokens and t6 has 15; both are in the pool. Token 0 is dropped. One checkpoint (Instruct), CPU reference traces, f64 analysis.
- The functional tests use a LOTO basis (the cross-text setting a serving system would face); an in-sequence basis would be better but costs k x 2304 per sequence and r90 is about 0.6 N, so it does not pay.
- The head KL uses the trace's y through norm+unembed with softcap 30, as loop-states_analyse.py does.
