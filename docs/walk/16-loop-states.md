# Loop and drafter states: which hidden states matter, measured over 6 texts

Chapters 13-15 followed one sentence through the model. This chapter asks a narrower question. The model computes hundreds of intermediate tensors per token, but only a handful are read by something downstream that matters: the next pass of the loop, the coda, the output head, or one of the two speculative drafters (incoai and RedHatAI DFlash2). Which ones are they, why do they exist, and what do they tell us about serving the model?

Data: 7 CPU-reference traces from the Instruct checkpoint. Prose (62 tokens), code, chat, numbers (64 each), a text with a repeated 14-token span (39), and the 16-token test sentence with and without BOS [M]. That is about 300 non-BOS tokens. Every number below is tagged: [M] measured on these traces, [S] from source code or config, [E] estimate. Each claim was recomputed by an independent verifier; where the verifier corrected a lens, the corrected number is the one shown. Details and scripts are in [loop-states/findings/](loop-states/findings/).

Visit map (from chapter 14): prelude L0-5 = visits 0-5; pass p of the loop L6-17 = visits 6+12p .. 17+12p; coda L18-23 = visits 42-47. A trace key like `41.partial_out` is the block partial after visit 41.

## 1. The states that matter

![Where every important state lives, who reads it, and the two drafters' taps. Dashed = cross-pass message bank; dotted = drafter taps.](img/16-state-map.png)
*Where every important state lives, who reads it, and the two drafters' taps. Dashed = cross-pass message bank; dotted = drafter taps.*


A reminder of the vocabulary (chapter 13): the residual is stored as finished **blocks** plus one open **partial** (the running sum of layer outputs since the last block border, every 6 layers). A layer reads a softmax mix over blocks and partial (AttnRes). So "B3^2" below means the sum of the outputs of L12-L17 in pass 2: one block, not the full residual.

| state | where (visit / trace key) | who reads it | why it exists | what we measured |
|---|---|---|---|---|
| **x0** | normed embedding, `00.partial_in` | every AttnRes mix; RedHat drafter part 1 | the only direct token-identity source | coda L19-22 put 0.15-0.18 attention weight on it [M]; the L23 v stream is 0.89-0.93 x0 [M] |
| **B1** | prelude sum L0-5, `05.partial_out` | every pass restarts from it | fixed starting point of each pass | identical in all 3 passes (max diff 0) [M]; dim 1943 carries mean abs 218 at rms 8.6 [M] |
| **B2^p** | L6-11 sum of pass p, `(11+12p).partial_out` | the bank of pass p+1 (k/v streams mid-core) | first loop block: where a token's lexical content is still worked on | does not converge: cos B2^0→1 0.87, 1→2 0.86 [M]; linearly blank about tokens (probe MRR at the mean-predictor level) [M] |
| **B3^0, B3^1** | L12-17 sum, visits 17, 29 | the bank of the next pass (attn and mlp streams read it) | the "workspace": a shared offset plus a per-token part | 82-83% of energy is one shared mean vector on dims 2027/2230/378 [M]; centred, it is high-rank (pooled PR 52) [M] |
| **tap40** | L12-16 of pass 2, `40.partial_out` | incoai part 3, RedHat part 2 | the state just before the export visit | most readable pre-coda state: logit-lens MRR 0.43 vs 0.36 for B3^2 [M]; only state with a t+3 linear gain beyond y (+0.023 MRR) [M] |
| **B3^2** | pass-2 L12-17 sum, `41.partial_out` = `42.partial_in` | coda (q and k streams), output query, RedHat part 3 | the **export state**: pass 2 rewrites B3 into what the coda reads | cos to B3^1 0.10-0.24 on every text [M]; L17 p2 alone writes 33-58% of its energy [M] |
| **f46** | coda L18-22 sum, `46.partial_out` | RedHat part 4 | the input partial of L23 | logit lens about equal to y (MRR 0.75 vs 0.77) [M]; linearly redundant with y in most probes [M] |
| **B4** | coda sum L18-23, `47.partial_out` | output query | the coda's answer | output query puts 0.79-0.85 on it [M]; lowest-rank state (pooled PR 12) [M] |
| **y** | `y`, final normed mix | head, both drafters (last part) | next-token predictor | head top-1 vs next token 0.46-0.86 per text [M] |
| **bank weights** | not traced; recomputed from blocks + queries (exact, max diff 0.0) [M] | the 48 message routes of passes 1-2 | the only pass-to-pass channel | one per-token "B2-ness" factor explains 31% of route variance [M] |
| tap4, tap22 | `04/22.partial_out` | incoai parts 1-2 | low and mid depth features | tap4 ≈ B1 subspace (overlap 0.67), tap22 ≈ B2^1 (0.64) [M]; tap22 is the weakest state in every probe family at k=1-2 [M] |

The super-relevant three are **B3^2**, **tap40** and **y**. y because everything needs it, B3^2 because the coda reads it heavily and it is made by a single visit, tap40 because it is the last place the loop's content is still close to token space. The rest are either the restart point (x0, B1), the scratch space (B2, B3^0/1), or near-copies of y (f46, B4).

## 2. The loop, explained through these states

![Each visit's write against its input. Only L17 in pass 2 writes nearly orthogonally (cos 0.03-0.11), on all 6 texts [M].](img/16-write-cos.png)
*Each visit's write against its input. Only L17 in pass 2 writes nearly orthogonally (cos 0.03-0.11), on all 6 texts [M].*

![Left: per token, B3 barely moves from pass 0 to 1 but rotates from pass 1 to 2. Right: pass 2 drops the three massive dims [M].](img/16-rotation.png)
*Left: per token, B3 barely moves from pass 0 to 1 but rotates from pass 1 to 2. Right: pass 2 drops the three massive dims [M].*

![Same layer, next pass. Writes agree (cos 0.6-0.97) until L16, then L17 pass 2 flips sign (cos -0.35 to -0.55) and keeps only about 2 of 8 experts [M].](img/16-pass-compare.png)
*Same layer, next pass. Writes agree (cos 0.6-0.97) until L16, then L17 pass 2 flips sign (cos -0.35 to -0.55) and keeps only about 2 of 8 experts [M].*

![What each later pass takes from the previous pass: weight on B2 (the rest is B3), per layer and stream, mean over 5 texts. Queries read B3; k/v at L7-9 and L14-15 pull B2 [M].](img/16-bank-routing.png)
*What each later pass takes from the previous pass: weight on B2 (the rest is B3), per layer and stream, mean over 5 texts. Queries read B3; k/v at L7-9 and L14-15 pull B2 [M].*


**Restart.** Every pass starts again from (blocks = [x0], partial = B1) [S refmath §5]. B1 is bit-identical in all three passes [M]. Later passes learn about earlier passes only through the bank.

**Bank.** Pass p ≥ 1 gets, per token and per position, the two blocks of the previous pass: (B2^(p-1), B3^(p-1)), 2 x 2304 values [S]. Each of the 48 (layer, stream) routes takes a 2-source softmax over them ([bank-routing](loop-states/findings/bank-routing.md)):
- attn and mlp streams read B3: weight on B2 0.10-0.33 at L6-10, 0-0.17 from L11 [M].
- k and v streams read B2 mid-core: L9 v 0.50 (p1) and 0.70 (p2), L8 v 0.40/0.54, L14 v 0.45/0.40 [M]. Pass 2 reads more B2 than pass 1.
- Who pulls B2 is set by context, not token type: content words and template tokens pull it most, whitespace, symbols and punctuation least. Digits pull B2 *less* than words at L8-9 (-0.15 at p1 L9 v) [M], the opposite of the hypothesis. On the second copy of a repeated span 74% of routes shift toward B3 [M].

**Controllers.** A message m enters through keep and gain: out = keep·d + gain·m [S refmath §4.2]. At L6 of passes 1-2 keep is 0.01-0.18 on the attention streams and the message is 2.5-6.5x the stream [M]. So the "restart from B1" is nominal for L6 attention: pass p's first layer runs on the previous pass's message. From L7 keep is 1.3-1.9 and the message is 0.4-0.9x the stream [M].

**Rotation.** The defining event of the loop ([rotation](loop-states/findings/rotation.md), [l17-export](loop-states/findings/l17-export.md)):
- B3 barely moves from pass 0 to 1 (median cos 0.925-0.946) and then turns almost orthogonal in pass 2 (0.10-0.24), on all 7 traces; 314 of 318 non-sink tokens are below 0.4 [M].
- It happens in **one visit**. Same-layer cos pass 1 vs pass 2 is 0.83-0.90 at L12-15, 0.72-0.79 at L16, and 0.10-0.18 at L17 [M].
- Visit 41 (L17, pass 2) is the only one of 45 non-border visits whose write is orthogonal to its input (cos 0.03-0.11; next lowest 0.16) [M]. It is a full-size write (0.76-1.33x its input) [M], it shares only 1.7-2.6 of 8 experts with L17 pass 1 (other core layers 3.3-5.9) [M], and its write points against L17 pass 1's write (cos -0.36 to -0.55) [M].
- Mechanism: L17 in passes 0-1 uses a token-independent hub of experts (two tokens share 3.7-6.7 of 8) to write the massive dims 2027/2230/378 into B3 [M]. L17 pass 2 switches to a token-specific spread (65-90 distinct experts in 64 tokens), cancels 42-100% of those dims and writes a token-specific vector [M]. B3^2's share in the old 3 dims falls to 0.10-0.16 [M].
- The attention pattern does **not** change: JS divergence of L17 p1 vs p2 is 0.06-0.11 nats, and k cos is 0.94-0.97 [M]. The export is a change in what is written, not in where it looks.

**No convergence.** B2 steps by about the same amount each pass (ratio |d12|/|d01| median 0.76-1.06) and its steps anti-correlate weakly (cos -0.08 to -0.24): damped correction, not contraction [M]. B3's second step is 3.0-3.8x its first [M]. The model is a trained 3-pass schedule in which pass 2 does a different job, not an iteration toward a fixed point [E].

**Coda read.** The coda reads B3^2 through its q and k streams: L18-22 single-query weight 0.27-0.59, L23 q 0.67-0.82, L23 k 0.46-0.55 [M]. The L23 v stream barely reads it (0.002-0.010) and is almost all x0 [M]. The output query weights B4 0.79-0.85, B3^2 0.08-0.14, B2^2 about 0.01 [M].

## 3. Drafters: what they read, and whether it is right

![Left: stopping before the coda loses the answer. Middle: tap precision options. Right: feeding the real drafters anything but the partial they get today makes them worse [M, from the findings files].](img/16-measured.png)
*Left: stopping before the coda loses the answer. Middle: tap precision options. Right: feeding the real drafters anything but the partial they get today makes them worse [M, from the findings files].*


| drafter | fc input, in order | trace keys | fc |
|---|---|---|---|
| incoai (5 layers) | tap4, tap22, tap40, y | `04/22/40.partial_out`, `y` | 2304 x 9216 [S] |
| RedHat (3 layers) | x0, tap40, B3^2, f46, y | `00.partial_in`, `40/41/46.partial_out`, `y` | 2304 x 11520 [S] |

Configs give ids [5, 23, 41, 48] (incoai, and TML's own bundled MTP) and [0, 41, 42, 47, 48] (RedHat), where id k = partial before visit k [S] ([mixed-vs-partial](loop-states/findings/mixed-vs-partial.md)).

**Is the tensor right? Yes.** sglang, vLLM and HF all capture the block partial before the visit, and the final normed y as the last id [S]. The engine feeds exactly that. Running the real drafter weights on the traces, teacher-forced, the mean accepted run is [M]:

| feed | incoai | RedHat |
|---|---|---|
| partial (as trained) | **1.87** | **2.01** |
| AttnRes-mixed stream | 1.81 (-3%) | 1.58 (-22%) |
| mixed, rescaled to partial rms | 1.83 | 1.94 |
| off by one visit | 1.71 | 1.91 |
| y only (taps zeroed) | 0.31 | 0.21 |

These runs are on short contexts and are not comparable to the engine's 4.18/4.61 tok/check [M]. What they show: the taps carry 83-90% of the run length, and most of the loss from mixing comes from **scale**, not direction (mixed-stream rms 0.67-0.96 vs partial 1.9-6.0) [M]. At the incoai taps the model's own q-mix puts 0.81-0.94 on the partial (cos to the partial 0.976-0.998) [M], so a mixed tap offers nothing. ref/README.md's "residual stream" for partial_in/out is a naming slip.

**Are the taps well placed?** Mostly ([tap-probes](loop-states/findings/tap-probes.md)).
- Zero-shot logit lens, k=1 MRR: y 0.77 ≈ B4 0.77 ≈ f46 0.75 ≫ tap40 0.43 > B3^2 0.36 > B3^1 0.32 > B3^0 0.25 ≫ tap4 0.12, B2 and tap22 at the mean-predictor level (about 0.1) [M]. The order of tap40 vs B3^2 depends on applying the final norm weight; without it they swap (0.19 vs 0.19) [M].
- With y and the anchor token in the probe, no tap adds significantly for t+2 or t+4. At t+3 tap40 adds +0.023 MRR and the RedHat set +0.028 [M]. That is a small effect on about 280 positions.
- The lens claim that "tap40 and B3^2 beat y at t+2 when used alone" (+0.03 MRR) reproduces, but the verifier showed the dense probe recovers only 0.28 MRR from y against 0.76 for the lens: it underfits y. This is downgraded to "probe artefact, not extra t+2 information" [M].
- RedHat brackets visit 41 with tap40 and B3^2, so its fc sees the export write for free. That plausibly explains part of its edge over incoai's tap22, the weakest state [E].
- Dense t+2..t+4 probes are close to chance at this sample size [M]. The drafters read taps through attention over all past positions, which these per-position linear probes cannot see. Acceptance tests decide.

## 4. Second-order findings

![Effective rank of each state after removing the mean: all are high, so low-rank compression of messages or drafter rings fails [M].](img/16-rank.png)
*Effective rank of each state after removing the mean: all are high, so low-rank compression of messages or drafter rings fails [M].*


**Adaptive passes: not per-token from pass deltas.**
- Evidence: exit-after-pass-p (output query over the blocks present after pass p) agrees with the final top-1 0.20 / 0.25 / 0.39 after passes 0/1/2, against 0.87-1.00 for B4 [M] ([convergence](loop-states/findings/convergence.md)). Easy tokens rotate B3 *more*: on the repeated span cos(B3^1, B3^2) falls 0.20 → 0.02 on 13 of 13 pairs while the loss falls 2.22 → 0.30 nats [M]. The B2 step ratio does fall there (1.14 → 0.72, 12 of 13) [M], but over all text, holding position fixed, its link to loss is weak (pooled rho 0.23; it holds on prose, chat and numbers, not on code) [M].
- Implication: keep the fixed 3-pass schedule. A per-token gate would need B2 plus a trained exit head and would cover at most about 20% of tokens [E].

**Pass skipping and KV sharing.**
- Evidence: pass-2 states at L6-L15 sit at cos 0.80-0.97 to pass 1 [M], and the export happens at L16-17. L17 k is cos 0.94-0.97 across passes, v only 0.78-0.87 [M]. The rotation depth is a free confidence signal after visit 41: partial Spearman with loss, holding position fixed, 0.11-0.24 (0.41 on the repeat text) [M, verifier-corrected; the lens first reported about twice that because of a double-applied norm].
- Implications [E, untested]: dropping pass 2 is ruled out because the coda reads B3^2. Two ablations are worth running: "pass-1 states for L6-15 plus real L16-17 in pass 2" (saves about 10 of 48 visits), and a K-only share at L17. Chapter 15 records that KV sharing across passes was lossy in Ouro, so both need a logit-KL test.

**Drafter feature compression and batching.**
- Low rank does not work. No state has a small shared subspace: pooled r90 is 90-165 of 303, spectra are power laws with no knee, and rank-256 compression still leaves 30% bank-message error, and rank 128 on y keeps only 31% head top-1 agreement [M] ([rank](loop-states/findings/rank.md)).
- Folding works. The drafter uses its features only through h = rmsnorm(fc(features)) per token [S dflash2.py]. Storing h (or accumulating W_p x_p per part) instead of the concatenated taps is exact up to sum order and is 4x (incoai) or 5x (RedHat) smaller: 4.6 KB vs 23 KB per token at bf16 [E arithmetic].
- Static routes can be folded too: L12 attn, L12 v and L13 attn put at most 3e-4 on B2 in both passes [M]. **L13 v cannot**: it reaches 0.45-0.50 on some tokens [M, verifier correction].
- Batching [E]: L17 passes 0-1 send most tokens to the same few experts, which is good for expert weight reuse and a hot spot for expert parallelism. L17 pass 2 is the opposite, with up to 90 distinct experts in 64 tokens.

**Precision of taps** ([precision](loop-states/findings/precision.md)).
- Massive dims are a constant offset: sign constant on 90-100% of tokens, 15-66% of raw energy, only 6-15% of the token-specific energy [M]. Per-tensor int8 on tap22 costs 0.172 relative error on the token-specific part (3% of energy), not the ">50%" feared [M].
- Per-row scales alone help little (0.135) [M]. Keeping K=16 static outlier dims in bf16 brings every tap within 1.8x of the int8 floor (0.012-0.019) [M]. Outlier ids carry over between texts (the top-1 dim is the same in every text at tap4/22/40) [M].
- Static per-channel scales are dangerous: chat template tokens push the hn error to 0.095 [M].
- Best option: quantise hn (the normed fc output), which has no massive dims. Plain int8 per-row gives 0.011-0.014 [M].
- The drafters are scale-sensitive (the -22% above), so tests should pin tap rms, not only output tokens [E].

**Pipeline and cluster handoff sizes.**
- Between passes only (B2, B3) per token crosses, 2 x 2304 = 9.2 KB at bf16 [S arithmetic]. It cannot be compressed by rank (above), only by dtype [M].
- The bank must arrive before L6, because L6 attention in passes 1-2 is built almost entirely from the message (keep 0.01-0.18) [M]. Pass p cannot start early on B1 alone [E].
- Prefix caches need only per-visit KV and conv state. Block states are position-local and are never read by later tokens [S refmath §5].
- A drafter-to-target link carries 11.6 KB per token for RedHat's 5 parts at int8+K16, or 2.3 KB for hn [E arithmetic].

**Interpretability.**
- B2 and B3^0/1 are linearly blank about tokens, while B3 becomes more readable pass by pass (lens 0.25 → 0.32 → 0.36) [M].
- L17 pass 2 trades unembed readability for coda readability: tap40 0.43 → B3^2 0.36 at k=1, 0.13 → 0.05 at k=2 [M].
- Pass 1 subtracts the bank message from the L14 value stream (gain -0.39) [M]. That is a concrete circuit to decompose with refmath §2.

## 5. Still open, and the next experiments

1. **Pass-2 ablations** (CPU ref, logit KL and top-1): coda from B3^1; pass-1 states for L6-15 plus real L16-17; skip pass 1; K-only share at L17. This decides every pass-skipping and KV-sharing idea above.
2. **Acceptance, not probes.** An engine acceptance run with (a) the fc folded to hn, (b) int8+K16 or int8 hn features, (c) f46 dropped. Linear probes cannot rank taps that a drafter reads through attention.
3. **Bigger sample.** About 300 tokens leaves AUCs at about ±0.07 and probe effects under 0.02 MRR in the noise [E]. About 10^4 positions [E] (engine dumps, or about 160 more 64-token CPU runs at about 200 s each [M per run]) would settle the t+2/t+3 ranking and the rank curves.
4. **Confidence signals vs acceptance.** Test cos(B3^1, B3^2), the B2 step ratio and the bank "B2-ness" factor as draft-length predictors against measured acceptance.
5. **Expert identity at L17.** Which experts form the pass 0/1 hub, and are they bias-driven?
6. **Base checkpoint and long context.** All of this is the Instruct checkpoint at T ≤ 64. Rotation deepens with position (cos 0.21-0.27 at tokens 1-15, 0.05-0.13 at 32-63 [M]), so long contexts may push it further.

Caveats: 7 short texts, one checkpoint, CPU reference (sum order not pinned), no ablations run. Every serving claim marked [E] is a prediction until tested.

Figures: `RUNS=<trace dir> python -I docs/walk/loop-states/figs.py` regenerates every image above from the traces.
