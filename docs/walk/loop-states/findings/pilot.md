# pilot: synthesis, checks and big-run plan (loop states x drafters)

Inputs: findings/drafter-taps.md, findings/loop-states.md, trace test16.npz (16 tok, Instruct, no BOS). No model rerun; one numpy check script (/tmp/pilot_check.py, read-only on the trace). Stats over tokens 1..15 unless said.

## (a) Ranked super-relevant hidden states

| rank | state | trace key | read by | why it exists |
|---|---|---|---|---|
| 1 | **B3^2** (pass-2 L12-17 block sum) | 41.partial_out = 42.partial_in | RedHat tap (after 41); coda AttnRes 0.47-0.83 [M loop-states]; y via output query 0.11 [M] | export/handoff state: pass 2 rotates B3 away from the shared massive dims so the coda can read it. Most token-specific loop state (fracVar 0.47 [M]). |
| 2 | **inc tap 40 / RH tap 40** (pass-2 L12-16 sum, input partial to L17) | 40.partial_out = 41.partial_in | both drafters | the state just before the visit that rewrites the core output (L17 p2 adds cos 0.10 to input, 0.76x size [M drafter-taps]). Bracketing L17 p2 with taps 40 and 41 gives RedHat the delta of that visit. |
| 3 | **y** (final normed hidden) | y | both drafters, head | next-token predictor; every drafter needs it, so no early start. |
| 4 | **f46** (coda L18-22 sum, input partial to L23) | 46.partial_out | RedHat | near-output state: cos_y 0.715 [M], logit-lens 14/16 [M loop-states]. |
| 5 | **B2^p** (core block 1 sums) | (11+12p).partial_out | bank of pass p+1 (k/v streams pull it, L9 v 0.58/0.85 [M]); inc tap 22 is B2^1 minus L11 | the oscillating state: steps p0->1 and p1->2 anti-correlate (cos -0.1..-0.75 [M]); does not converge. |
| 6 | **inc tap 22** (pass-1 L6-10 sum) | 22.partial_out | incoai | mid-depth, mid-loop; cos 0.87 to pass-0 same layer, so pass 0 needs no tap [M]. 57% energy in massive dims [M]. |
| 7 | **inc tap 4 ~ B1** (prelude L0-4 sum) | 04.partial_out | incoai | low-depth summary; B1 is the restart point of every pass (exact, max diff 0 [M]). Carries dim 1943 massive (B1 mean abs 218 [M]). |
| 8 | **x0** (normed embedding) | 00.partial_in | RedHat; every AttnRes | only token-identity source; coda reads it 0.15-0.18 [M]. |
| 9 | **bank weights** (2-source softmax per layer/stream/token) | not traced directly; derivable from in_q/in_k/in_v + weights | passes 1-2 | the only pass-to-pass channel; token-dependent (L9 v 0.28-0.93 [M]). |
| 10 | **B3^0, B3^1** | 17/29.partial_out | bank only | near-rank-1 workspace (PR 1.3, top-1 share 0.86 [M]); low drafter value. |

## (b) Verified on test16 (my own recompute, [M])
- Tap identity: partial_in(v) == partial_out(v-1) for v=5,23,41, max|diff| = 0. Layers of visits 5/23/41/46 = 5/11/17/22 [M]. So incoai taps are inputs to L5, L11(p1), L17(p2); visit 46 is L22, its output is the input to L23.
- Loop restarts: 05.partial_out == 06/18/30.partial_in exactly; B3^2 == 42.partial_in exactly [M].
- **B3 rotation (headline of loop-states):** median cos B3^0->B3^1 = 0.933, B3^1->B3^2 = 0.241 (report 0.245); rel. change p1->p2 1.139 (report 1.14); step ratio |d12|/|d01| = 3.04 (report ~3.0) [M]. CONFIRMED.
- **B2 non-convergence:** cos 0.869 / 0.864 (report 0.870/0.858) [M]. CONFIRMED.
- **Massive-dim shift:** B3^0 top-3 dims {2027, 2230, 378} hold 0.771 of squared norm; B3^2 top-3 share 0.107 with dims {924, 940, 1943} [M]. CONFIRMED (report 0.095; dim set differs only in 3rd place).
- **Tap scales/cos (drafter-taps):** tap RMS (mean t1..15) 4: 5.23 (median 5.07), 22: 3.62, 40: 2.93, x0 1.04, y 3.60; cos_y median 0.171/0.174/0.378/0.715 for taps 4/22/40/46 [M]. CONFIRMED (report used means; tap40 0.36 vs my median 0.378).

## (c) Disagreements, errors, unverified assumptions
1. **Naming conflict, likely the biggest risk.** ref/README.md calls partial_in/partial_out "residual stream before and after"; Drafter.swift says taps are "the residual stream after visit v". Both reports show they are block-local partials (not the AttnRes-mixed stream, not a full residual sum). Whether the drafters were *trained* on partials or on HF-style hidden_states that may differ is not checked anywhere in the repo [E]. If training used a different tensor, both drafters are fed off-distribution features and acceptance (4.18/4.61 [M drafter-taps]) is below what it could be. Needs one check against the upstream modeling code or a feature-swap acceptance test.
2. **RedHat id mapping** ([0,41,42,47,48] -> taps [-1,40,41,46]+y) is the engine's reading, not independently verified (drafter-taps says so). Unchecked too: whether HF id 0 is normed x0 (trace x0 RMS 1.04 = normed [M]) or the raw embedding.
3. **"Loop does not converge" is over-read as "pass 2 is the same map, run again".** refmath gives per-pass controllers/messages, and pass 2 has a 2-pass-old bank, so pass 2 may be a *different function* by design [E]. Rotation means "trained 3-pass schedule", not "unstable fixed-point iteration". The early-exit conclusion holds; the dynamics framing should be phrased carefully.
4. **Logit lens on exit mixes** uses the final output_query, which was trained only on the coda mix. KL 5-6 for p=0..2 is a lower bound on how decodable the loop states are, not proof that no pass is "almost done". A tuned lens is needed to make that claim.
5. Small number drift: drafter-taps reports means, loop-states medians; e.g. tap 4 RMS 5.23 (mean) vs 5.07 (median), B3 top-3 share 0.095 vs 0.107. Not errors, but tag the statistic.
6. **Sample caveat:** one 16-token prompt with no BOS; token 0 is a sink (loop-state RMS 2.5x [M]). Effective-rank numbers saturate at the cap of 15. Every structural claim above is n=1 prompt.

## (d) Big-run plan
### Texts (Instruct checkpoint; ~64 tokens each unless noted)
| tag | text | purpose |
|---|---|---|
| T1 prose64 | narrative paragraph, starts with BOS | baseline; tests whether the B3 rotation holds without the sink artefact |
| T2 code64 | short Python function plus docstring | high-acceptance regime for drafting; tests whether syntax tokens change the bank routing |
| T3 chat64 | chat-template user/assistant turn (special tokens) | the real serving distribution; template tokens as sinks |
| T4 num64 | arithmetic/dates/digit lists ("17+25=42, ...") | the loop's "reasoning" use; tests whether pass 2 rotates more on hard tokens |
| T5 rep64 | prose with a repeated 20-token span (copy/induction) | the second copy should be easy: a test for per-token convergence |
| T6 test16-bos | test16 text with BOS | isolates the sink effect against the existing trace |

### Runs (CPU ref, via slot.sh, at most 4 at once, E-cores)
`docs/walk/loop-states/slot.sh <tag> uv run --with numpy --with tokenizers==0.23.1 ref/run.py /Users/umang/models/Inkling-2-Mini-Instruct --text <file> --max-tokens 64 --trace $RUNS/<tag>.npz`
- Wave 1 (small test): T6 only (16 tok, ~98 s [M from test16.log], 89 MB [M]). Check that the analysis scripts run unchanged and that the BOS sink moves.
- Wave 2: T1, T2, T3, T4 at once (4 slots). About 5 min each [E; no KV cache, so attention grows ~T^2 but MoE/linear work dominates, ~4x]. About 360 MB each [E, 4x89].
- Wave 3: T5 (plus a 128-token prose run if wave 2 ran under 6 min [E]).
- Total disk about 2.2 GB [E]. Delete the .npz files after the analysis is extracted (cleanup rule).

### Analysis lenses and hypotheses
1. **Rotation universality:** per text, cos(B3^1,B3^2) and the massive-dim share. H1: cos < 0.4 on all texts and all non-sink tokens. If it fails on code/chat, the "export state" story is distribution-specific.
2. **Per-token convergence:** |B2^2-B2^1|/|B2^1-B2^0| per token vs next-token loss. H2: low-loss / repeated tokens (T5 second copy) show smaller pass deltas, which would give a per-token adaptive-pass signal even though the mean does not converge.
3. **Bank routing by token type:** B2-vs-B3 weight per (layer, stream) clustered by token class (code symbol, digit, template, word). H3: the k/v streams of L8-9/L14-15 pull B2 more on digits and code.
4. **Tap information content:** linear probe (ridge, CPU, leave-one-text-out) from each tap to y and to the next-k token embeddings (k=1..4). H4: tap 40 and B3^2 carry most of the k>=2 information; tap 4 carries near zero beyond x0. This ranks taps by drafter value without training.
5. **Partial vs mixed stream:** recompute the AttnRes-mixed input of L5/L11/L17 from the trace blocks and compare its probe score with the raw partial tap. H5: the mixed stream predicts y and future tokens better, which would make a retrained drafter tapping mixed inputs worth testing.
6. **Massive dims and precision:** quantise taps (per-tensor int8, per-row int8, bf16) and measure probe and fc-output error. H6: per-tensor int8 destroys over 50% of the token-specific energy on tap 22; per-row scales keep it.
7. **L17-p2 delta:** the expert-overlap and cos of the L17 p2 contribution across texts. H7: it is always about orthogonal (cos < 0.2) with less than 3/8 expert overlap with p1, which identifies L17 p2 as the single "export" visit.
8. **Effective rank at T=64:** PR of the centred states. H8: B3^2 and the drafter taps exceed rank 30 while B3^0/1 stay near rank 1 plus noise. This sets how much a low-rank feature compression (for multi-sequence drafter rings) can save.

Second-order targets this plan supports: an adaptive pass count per token (lens 2), compressing the drafter feature ring for batching (lenses 6 and 8), a retrained drafter on mixed taps (lens 5), and pipeline hand-off sizes per pass (bank = 2x2304 per token [S]).
