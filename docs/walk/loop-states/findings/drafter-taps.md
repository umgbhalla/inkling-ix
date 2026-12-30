# drafter-taps: which hidden states the DFlash2 drafters read, and what is in them

Trace: test16.npz (16 tokens, Instruct, CPU ref) [M]. Scripts: docs/walk/loop-states/findings/drafter_taps.py, drafter_taps2.py.
Stats are over tokens 1..15 as mean [min,max]; token 0 is listed apart (sink-like outlier). cos = cosine, rel = |a-b|/|b|.

## 1. What each drafter reads [S]

Visit v = layer: prelude 0-5 = L0-5, pass p core = 6+12p+(L-6), coda 42-47 = L18-23. GLOBAL = {L5, L11, L17, L23} (ref/ixref/model.py:7).
So visit 5 = L5, visit 23 = pass1 L11, visit 41 = **pass2 L17**, visit 47 = L23. All three incoai taps are inputs to global layers, one per stage
(prelude, pass1, pass2); pass 0 has no tap. Confirmed from the trace layer list [M].

| Drafter | fc.weight | Feature parts, in order (engine/Drafter.swift:29-32) | Each is |
|---|---|---|---|
| incoai (5 layers, 32 heads) | [2304, 9216] = 4 parts | after v4, after v22, after v40, y | partial before global visits 5 (L5), 23 (L11 p1), 41 (L17 p2); y |
| RedHatAI (3 layers, 24 heads) | [2304, 11520] = 5 parts | x0, after v40, after v41, after v46, y | config aux_hidden_state_layer_ids [0,41,42,47,48] in HF hidden_states numbering (id k = output of visit k-1) |

- Tapped tensor: the AttnRes **partial** (running sum inside the current block, ref model.py visit()), not the mixed stream a layer reads (attn_res over
  blocks+partial). Trace check: partial_in(v) == partial_out(v-1) exactly for v=5,23,41 [M]. y = final rmsnorm(attn_res(output_query)) with norm.weight.
- Hence content: tap5 = sum of L0..L4 outputs (x0 is in blocks, not in partial); tap23 = sum of pass1 L6..L10 (prelude and x0 excluded);
  tap41 = sum of pass2 L12..L16. RedHat out41 = B3 of pass 2 (the full core result L12..L17 that enters the coda); out46 = coda partial before L23.
  Only RedHat gets x0 explicitly.
- No norm on the taps. Both drafters: concat parts (f32 in the engine, bf16-rounded in ref) -> fc (bf16) -> rmsnorm(hidden_norm) -> per-layer k,v of
  the drafter (ref/ixref/dflash2.py context(); kernels drafter.metal draft_keep then gemm). The context is only k/v; the queries come from the anchor +
  7 mask embeddings (incoai: normed embeddings, RedHat: raw).
- Index-mapping caveat: RedHat ids -> engine taps relies on HF counting x0 as hidden_states[0] and treating the partial as the layer output [S engine];
  RedHat acceptance in the engine (4.61 tok/check vs incoai 4.18 [M], probes/speculation/README.md) argues it is right.

## 2. Measured on test16 [M]

| Tap | rms | cos x0 | cos y | token anisotropy (mean pairwise cos) | max abs/rms |
|---|---|---|---|---|---|
| x0 | 1.055 [0.94,1.23] | 1 | - | 0.277 | 23 |
| tap5 (in L5) | 5.23 [4.34,6.47] t0 6.90 | 0.261 | 0.170 | 0.662 | 25.5 |
| tap23 (in L11 p1) | 3.55 [2.89,4.34] t0 6.32 | 0.097 | 0.167 | 0.788 | 29.2 |
| tap41 (in L17 p2) | 2.95 [2.53,3.48] | 0.089 | 0.355 | 0.611 | 14.2 |
| out41 (B3 p2, RedHat) | 3.88 [3.38,4.50] t0 5.90 | 0.095 | 0.307 | 0.562 | 11.4 |
| out46 (in L23, RedHat) | 2.02 [1.82,2.25] | 0.112 | 0.706 | 0.709 | 15.6 |
| y | 3.65 [3.01,4.11] | - | 1 | 0.479 | 11.1 |

- Taps are near-orthogonal to each other: cos(5,23) 0.256, cos(5,41) 0.214, cos(23,41) 0.398. Participation ratio of the 5 unit vectors
  [x0,tap5,tap23,tap41,y] = 4.06 of 5 per token: the fc gets ~4 independent directions, little redundancy.
- rms differs 5x across parts (x0 1.06 vs tap5 5.23) and the engine feeds them unnormalised into one fc: fc must absorb the scales; any change in
  partial scale (e.g. a folded constant, a block boundary moved) silently re-weights the drafter.
- Massive-activation channels: tap5 argmax channel 1943, tap23/tap41 channel 2027, x0 378, y 2230 (max/rms 14-29). Low-precision storage of
  taps (bf16/fp8 ring) must keep these.

### Same layer across passes (the loop question)

| Pair | cos | rel | rms ratio |
|---|---|---|---|
| in L11: p1 (v23) vs p0 (v11) | 0.870 [0.76,0.95] | 0.539 | 1.10 |
| in L11: p2 (v35) vs p1 (v23) | 0.888 | 0.496 | 1.13 |
| in L17: p1 (v29) vs p0 (v17) | 0.897 | 0.540 | 1.20 |
| in L17: **p2 (v41) vs p1 (v29)** | **0.751** [0.69,0.81] | 0.802 | 1.20 |
| in L17: p2 (v41) vs p0 (v17) | 0.678 | 1.060 | 1.44 |
| B2 out L11: p1 vs p0 / p2 vs p1 | 0.862 / 0.850 | 0.505 / 0.572 | |
| B3 out L17: p1 vs p0 (v29 vs v17) | 0.936 | 0.374 | 1.01 |
| **B3 out L17: p2 vs p1 (v41 vs v29)** | **0.253** [0.18,0.38] | 1.151 | 0.87 |

Pass-to-pass rel diff of partial_in per core layer (p1/p0, p2/p1): L7 1.04/0.38, L9 0.72/0.46, L11 0.54/0.50, L13 0.63/0.61, L15 0.65/0.60,
L17 0.54/**0.80**. The loop is not converging to a fixed point: p2 vs p1 is not smaller than p1 vs p0 past L12, and the gap grows with depth.

- tap23 is ~87% aligned with what pass 0 has at L11 (cos 0.87): pass 1 refines pass 0. A pass-0 tap would be mostly redundant with tap23,
  which is a plausible reason the trainers skipped pass 0.
- tap41 is the most pass-specific input (cos 0.75 to pass 1, 0.68 to pass 0), and its own visit is a rewrite: L17 in pass 2 adds A+F with
  cos 0.104 to its input and 0.76x its rms (vs v23: cos 0.46, 0.41x); expert overlap with L17 pass 1 is 1.9/8 (L11 p1 vs p0: 4.8/8, L11 p2 vs p1: 4.0/8).
  B3 of pass 2 ends up at cos 0.25 to B3 of pass 1, while B3 p1 vs p0 is 0.94. Pass-2 L17 is where the core output becomes "the coda's input"
  rather than "next pass's bank". RedHat straddles exactly this visit (taps after v40 and v41).
- At L17 p2: q/k inputs stay close to pass 1 (in_k cos 0.956, cached k cos 0.965) but in_v (0.749) and moe_x (0.740) move: the change is in what is
  written and which experts fire, not in the attention pattern.

## 3. Why these taps exist (interpretation [E])

- DFlash/EAGLE-3 style: low, mid, high depth features plus last hidden. Low (tap5) carries token/local syntax (highest cos to x0 among taps, 0.26),
  mid (tap23) the refined pass-1 context, high (tap41 / out46) is already near the output (cos to y 0.36 and 0.71). y alone predicts token t+1;
  the other parts let the drafter guess t+2..t+8 without the target's own future computation.
- Global-layer inputs are where the state is about to do full-history retrieval, so they are "query-ready" summaries; on a hybrid local/global
  model they are also the only visits whose input must be summarising more than a 1024-token window.
- Because taps are block partials, they are deltas, not full states: tap23 excludes x0 and the prelude, so the drafter must recover token identity
  from tap5/y (incoai) or x0 (RedHat).
- RedHat leans late (x0 + 3 late taps + y): 4.61 vs 4.18 tokens kept per check [M, README]. Consistent with late states being both closer to y
  and the most pass-2-specific (above).

## 4. Second-order effects

- Cost [S Drafter.swift/drafter.metal, E arithmetic]: taps are copies of states computed anyway (draft_keep, 2304 floats each). fc is the
  extra compute: incoai 2304x9216 = 21.2 M MAC/token (42.5 MB bf16 weights), RedHat 2304x11520 = 26.5 M MAC/token (53 MB). Feature ring row
  = (parts+2)*2304+2048 floats: incoai 15872 f32 = 62 KiB/token, RedHat 18176 = 71 KiB; x512 rows = 31 / 35.5 MiB per sequence.
- Drafter KV: k,v 1024 bf16 each = 4 KiB/token/layer -> incoai 20 KiB/token (5 layers), RedHat 12 KiB (3 layers); ring of 4096 rows.
  Target global KV is 32 KiB/token (refmath.md:241) so the drafter KV is 38-63% of target global KV per token [E]: large for batching.
- No early start: every drafter needs y, so the full 48 visits must finish for every committed token; taps at v4/v22 do not allow
  overlap of the drafter with the tail of the check except for tokens already committed (engine pipelines: startDeferred).
  A drafter trained on taps <= v35 + no y could start after 36 of 48 visits [E idea].
- Loop variants: since tap41 and out41 are the most pass-2-specific states, any change to the number of passes (2 or 4 passes, early exit
  after pass 1) shifts exactly the parts the drafters weight most; expect acceptance to drop unless retrained. tap23 (cos 0.87 to pass 0)
  is the robust one.
- Exactness: drafter output never changes tokens (greedy check, drafter.metal header). Only committed tokens' features are read (catchUp /
  makeRoom), so rejected guesses do not leak. Features computed in multi-token checks vs single steps differ only by sum order [S README].
  Taps can be stored at bf16 or lower; only acceptance is at risk, so measure acceptance, not bits.
- Batching/cluster: features and drafter KV are per sequence; the Drafter keeps one ring (single sequence). Batch decode needs
  B rings (31-36 MiB each at f32, halve with bf16) and one batched fc gemm of B x 9216/11520 per step [E].
- Ideas worth testing [E]: (a) feed the mixed stream (attn_res output = in_q) instead of the partial, so each tap carries x0+prelude;
  (b) pre-normalise each part (rms spread 1-5x); (c) a Base-trained drafter with RedHat's late taps (README: Base acceptance is the limit).
