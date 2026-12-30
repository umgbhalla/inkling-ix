# loop-states: what the loop's internal states look like on test16

Trace: `test16.npz`. It holds 16 tokens of "The cat sat on the mat. It was warm, and the dog ..." from the Instruct checkpoint. There is no BOS, so token 0 "The" acts as the attention sink. All numbers are [M] from this one trace unless tagged. Caveats: T=16 caps every rank at 16, there is only one prompt, and the trace was made on the CPU reference path.
Script: `docs/walk/loop-states/findings/loop-states_analyse.py`. It ran once through slot.sh (tag loopstates-analyse-v1) and made no new model run. It reads the trace plus the checkpoint's F32 queries, norm and unembed.

## 0. Which state is which (checked exactly, max|diff| = 0 [M])
| state | definition | trace key |
|---|---|---|
| x0 | normed embedding, block 0 | 00.partial_in |
| B1 | prelude output, sum of L0-5 | 05.partial_out = 06/18/30.partial_in (every pass restarts from B1) |
| B2^p | sum of L6-11 in pass p | (11+12p).partial_out = (12+12p).partial_in |
| B3^p | sum of L12-17 in pass p | (17+12p).partial_out; B3^2 = 42.partial_in (coda input partial) |
| bank_p (p>=1) | (B2^(p-1), B3^(p-1)), per token, same position | — |
| B4 | coda partial, sum of L18-23 | 47.partial_out |
| y | RMSN(AR([x0,B1,B2^2,B3^2,B4]; output_query)) | y |
| incoai taps | partial after visits 4, 22, 40 (= before 5, 23, 41) | 04/22/40.partial_out |
| RedHat taps | x0, after 40, after 41 (=B3^2), after 46, then last hidden | aux_hidden_state_layer_ids [0,41,42,47,48] [S config.json]; fc 2304x11520 = 5 parts [S header]; Drafter.swift taps [-1,40,41,46] [S] |

Note: the drafter "hidden states" are **partials** (block-local sums), not the AttnRes-mixed residual. For example, incoai f22 is B2^1 without L11 (cos 0.962 to B2^1 [M]), and f40 has cos 0.82 to B3^2 [M].

## 1. Why each state exists
- **x0**: the only token-identity source. Every layer can read it straight through AttnRes. The coda reads it hard: L19 0.15, L21 0.15, L22 0.18 attn weight [M].
- **B1**: the loop's fixed point of departure. Every pass resets to (blocks=[x0], P=B1) [S refmath §5]. B1 is computed once and is the same in all three passes.
- **B2^p / B3^p**: the two AttnRes blocks of the 12-layer shared core. They exist because of the block structure (a border every 6 layers). The next pass sees them **only** through the message bank, which is a 2-source normalized AttnRes per (layer, stream). Pass p also sees earlier tokens only through its own per-pass KV/conv cache.
- **bank**: carries pass-to-pass state per token. It is position-local. No other token's B-state enters through it.
- **B4 / y**: the coda's sum and the head input. The output query puts 0.83 on B4 and 0.11 on B3^2, with x0 0.035, B1 0.015 and B2^2 0.013 [M].

## 2. RMS (median over tokens) [M]
x0 1.04, B1 8.56, B2^0/1/2 4.64/4.63/4.91, B3^0/1/2 4.50/4.48/3.88, B4 2.75, y 3.60. Token 0 (sink) is inflated in the loop states: B2^0 11.9, B3^0 10.3. The inflation shrinks pass by pass (B3^2 5.9) [M].
The partial RMS does **not** grow across passes (no blow-up), because each pass restarts from B1. Inside the core, B3^2 is about 14% smaller than B3^1.

## 3. Convergence across passes: there is none. Pass 2 is a different computation [M]
| | cos 0->1 | cos 1->2 | cos 0->2 | relDelta 0->1 | relDelta 1->2 | abs(d12)/abs(d01) |
|---|---|---|---|---|---|---|
| B2 (median) | 0.870 | 0.858 | 0.843 | 0.52 | 0.58 | ~1.0 (0.66-1.52) |
| B3 (median) | 0.932 | **0.245** | 0.184 | 0.37 | **1.14** | **~3.0** (2.6-3.6) |
- B2 keeps moving by about the same amount each pass, and the steps anti-correlate: cos(d01,d12) is around -0.1 to -0.75. That looks like oscillation or correction, not contraction. A fixed-point or early-exit test would fail here.
- B3 barely changes from pass 0 to 1 (cos 0.93), then rotates almost orthogonally in pass 2 (cos 0.18-0.38 on all tokens). B3^0 and B3^1 carry the shared massive direction: dims 2027/2230/378 hold 69-78% of the squared norm. B3^2 drops it (top-3 share 0.095, top dims 924/940/548). So pass 2's L12-17 writes an **export state** shaped for the coda, which reads B3^2 at 0.47-0.83 attn weight on L18-23.
- Logit lens over exit-mixes AR([x0,B1,B2^p,B3^p]; output_query): KL(final||lens) median is 5.5 / 5.1 / 6.3 for p=0/1/2, and top-1 agreement with the final output is 7 / 7 / 6 of 16. With the coda, B4 gives KL 0.71 and agreement 12/16. **The coda does most of the output work, and no pass is "almost done".**

## 4. Message bank: what later passes actually read [M]
Below is the AttnRes weight on B2^(p-1) (the rest goes to B3^(p-1)), as the mean over tokens 1-15.
- The attn-q and mlp streams read mostly **B3**: L6-10 put 0.1-0.3 on B2, and L11-17 put 0.00-0.05 on B2.
- The k/v streams read a lot of B2 in the first half. L9 v puts 0.58 on B2 in p1 and 0.85 in p2. L14-15 v put 0.42-0.44 on B2.
- Pass 2 leans more on B2 than pass 1 does (L8 k 0.31->0.51, v 0.38->0.63).
- Weights vary a lot per token (L9 v ranges 0.28-0.93 in p1). The message routing is token-dependent, not a fixed blend.
- Effect on depth mixing: at L6, MLP AttnRes weight on [x0,B1,A] is [0.02,0.35,0.63] in pass 0 and [0.003,0.08,0.92] in pass 1. With messages, the MLP input comes almost entirely from this layer's attention output, which carries the message. Similarly, L7-11 attn put 0.68-0.84 on the current partial in pass 0 and 0.84-0.94 in passes 1-2.

## 5. Token specificity and effective rank [M]
Reading the columns: fracVar is the share of energy left after removing the per-dim token mean. PR is the participation ratio (sum s^2)^2 / sum s^4 of the raw [16,2304] state. PRc is the same after row-normalizing and centering (cap 15).
| state | fracVar | mean pairwise cos | PR raw | top-1 share | PRc |
|---|---|---|---|---|---|
| x0 | **0.66** | 0.29 | 5.4 | 0.39 | 8.8 |
| y | 0.50 | 0.46 | 3.4 | 0.52 | 9.4 |
| B3^2 | 0.47 | 0.53 | 3.2 | 0.54 | 10.2 |
| B2^0/1/2 | 0.43/0.38/0.38 | 0.67-0.69 | 2.3-2.4 | 0.61-0.63 | 6.9-8.9 |
| inc f40 | 0.40 | 0.58 | 2.6 | 0.61 | 9.6 |
| B1 | 0.34 | 0.65 | 2.2 | 0.66 | 10.8 |
| B4 | 0.28 | 0.73 | 1.7 | 0.76 | 9.1 |
| B3^0/1 | **0.19/0.15** | 0.87-0.89 | **1.3** | 0.86-0.87 | 8.6-10.4 |
- After x0, the most token-specific loop state is **B3^2**. The least specific are **B3^0 and B3^1**, which are close to rank 1: a common-mode vector plus a small per-token part.
- Once the common mode is removed, every state spreads over about 7-10 of 15 dims [M]. That is close to the cap, so the token-specific part is high-rank. 16 tokens cannot resolve it further.
- Massive dims [M]: B1 dim 1943 has mean abs 218 (rms 8.6). The B2/B3 core states share dims 2027, 2230 and 378, which hold 44-78% of the squared norm. These are token-invariant (sink- or bias-like). B3^2, B4 and y move to other dims (924/940, 569/940, 2230/1219).

## 6. Second-order consequences
**Drafters**
- incoai taps (after visits 4, 22, 40) are mid-loop partials. f4 is about B1 (cos 0.92). f22 is about B2^1 (cos 0.96) and is 57% massive-dim energy. f40 is about B3^2 (0.82). Its logit lens agrees with the final output on 6/16, KL 6.9.
- RedHat taps the late states. f46 has cos 0.94 to B4, its logit lens agrees 14/16 with KL 1.2, and the RedHat drafter also gets the last hidden state. So RedHat is fed near-output states, and incoai is fed loop-internal ones. [E] RedHat should be less sensitive to the loop's pass-2 rotation, and incoai's quality rests on how its fc and hidden_norm handle the common-mode dims 2027/2230/378.
- Feature precision: 2-3 dims carry up to 57-78% of the energy. Per-tensor fp8/int8 on the taps would wipe out the token-specific part [E]. Use per-row scales, or keep the taps bf16. Row-RMS normalization (hidden_norm) is also dominated by those dims.
- A self-speculative "skip pass 2" drafter looks poor. B3^1 and B3^2 are near-orthogonal (cos 0.24), and the coda puts heavy weight on B3^2, so feeding B3^1 to the coda is off-distribution [E]. This needs a measured run before anyone builds it. Exit-before-coda is useless (agreement 6-7/16).

**Caching and pass skipping**
- B-states and the bank are per-token and per-position. A prefix cache needs only the 48 per-visit KV caches and the conv states [S refmath §1/§7]. B1/B2/B3 never need storing across requests. Inside a decode step the bank costs 2×2304×bf16 = 9.2 KB per token per pass [S arithmetic].
- B2 does not converge, and B3 flips in pass 2. Adaptive pass count (stop when B_p ≈ B_(p-1)) is not supported by this data. The model is trained for exactly 3 passes, and the final pass does a different job [M, one prompt].
- B1 is shared by all passes. A shorter pass schedule could reuse it, and it is also the cheapest "prelude cache" if prelude layers were ever split out.

**Batching and clusters**
- No state crosses tokens except attention KV per visit. Pipelining passes across devices would hand off only (B2,B3) per token (9.2 KB) plus that pass's KV ownership. The KV for passes 1-2 lives in cache layers 24-47, so each pass's KV could live on the device that runs that pass [E design].
- Messages are a 2-source softmax per (layer, stream, token), computed from the token's own row. That is embarrassingly parallel across a batch, with no reduction across requests.

**Interpretability**
- Pass 0 and pass 1 B3 look like a "workspace" (common mode plus a small token part). Pass 2 B3 is the "answer handoff". The bank's attention queries read B3 almost exclusively from L11 on. The k/v streams pull B2 for mid-core layers (L8-9, L14-15).
- The decomposition out = Σ c_n·S_n (refmath §2) together with these weights gives per-layer attributions of how much each layer reads each pass. The coda reads x0 and B1 directly (0.15-0.22 in L19-22), skips B2^2 at L21 (0.03), and leans on B3^2.
- Token 0, with no BOS, is a sink: its loop-state RMS is 2.5x the median. Exclude it from statistics (this report excludes it where it says tokens 1-15).

## 7. Open follow-ups (not run)
1. Repeat on a longer prompt (T≥256) to get PR beyond the 16 cap and to see whether the B3 pass-2 rotation holds on other text.
2. A coda-from-B3^1 ablation via ixref, to measure the logit KL of skipping pass 2 (slot.sh, CPU).
3. Project the drafter fc.weight onto massive dims 2027/2230/378 to see whether incoai or RedHat suppress them.
