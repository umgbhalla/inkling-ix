# bank-routing (H3): who pulls B2 vs B3 through the cross-pass message bank

Lens H3 of findings/pilot.md. Traces: T1-T6 (Instruct, BOS first; 62/64/64/64/39/16 tokens), so 303 tokens at pos>0 [M]. BOS is excluded from every statistic. No model run. Scripts are in this folder:
- `bank_routing.py OUT.npz tag..` does the per-token recompute.
- `bank_routing_agg.py OUT.npz` makes the tables.
- `bank_routing_extra.py OUT.npz` covers surprisal, content vs function words and the T5 repeat.
- `bank_routing_pos.py OUT.npz` is the position control.

Full printed output is in `bank_routing_out.txt`.

## Method
- **Bank weight.** For pass p in {1,2}, core layer L6-17 and stream s in {attn,k,v,mlp}, w_B2 = softmax over (B2^(p-1), B3^(p-1)) of q̃·x_n·r_n (refmath A2-A5, L3). The queries are `middle_cycle_cross_pass_queries[2j]` for attn and `[2j+1]` for mlp, and `_kv_queries[2j]`/`[2j+1]` for k/v, with j = L-6. The logit difference LD = l_B2 - l_B3 is analysed too, because it is linear in the states.
- **Controller (L4).** d is recomputed from the traced blocks: the AttnRes of [x0,(B1),(B2^p)] plus partial_in, or the MLP AttnRes with A. Then m = AR(bank), keep = 1-tanh(F·h) and gain = tanh(G·h).
- **Exactness check.** The recomputed controller output equals the traced `in_q/in_k/in_v`, and RMSN(ctrl_mlp) equals the traced `moe_x`. max|diff| = **0.0** on all 96 routes x 6 texts [M]. So every weight and gain below is the model's own value, not an approximation.
- **Token classes.** word (alphabetic) n=187, split further into content n=118 and function words (stoplist) n=69. Also punct (.,;:!?'") n=31, digit n=26, code/operator symbol n=27, whitespace/newline/indent n=27, special template token n=5.
- **Tests.** Class effects use a permutation test (2000 perms). eta² is the share of LD variance explained by class or by text. Structure comes from a PCA over tokens of the 96 z-scored LD routes. Surprisal is -log p(tok_t) from the traced y through the head.

## 1. Mean routing (pooled; the per-text spread is in bank_routing_out.txt §C) [M]
- **attn-q and mlp streams read B3.**
  - L6-10: w_B2 is 0.10-0.33.
  - L11-17: 0.00-0.17.
  - L12/L13 attn and v are exactly 0.000. The softmax saturates, so these routes take B3 alone, on every token and in both passes.
- **k/v streams read B2 mid-core.**
  - L9 v: 0.50 in p1, 0.70 in p2. This is the largest route.
  - L8 v: 0.40 / 0.54.
  - L8-9 k: 0.33-0.50.
  - L14 v: 0.45 / 0.40.
  - L15 v: 0.20 / 0.35.
- **Pass 2 pulls more B2 than pass 1 on k/v at L7-11 and L15-17**, for example L9 k 0.35->0.50 and L11 v 0.06->0.23. The attn and mlp streams barely change. The B2-vs-B3 preference of a token is partly stable across passes: corr(LD_p1, LD_p2) on the same route is 0.23-0.79, median about 0.5.
- **Text-level spread is as large as class spread.** For L9 v in p1: chat 0.635, prose 0.579, rep 0.526, code 0.449, num 0.388. In p2: prose 0.834 down to code 0.629. eta²_text is 0.03-0.35, which is the same order as eta²_class (0.01-0.29).

## 2. H3 test: do digits and code symbols pull B2 more on k/v at L8-9 and L14-15? **REJECTED**
Shift is w_B2(class) - w_B2(word), pooled [M]. p is the permutation p-value.

| route | digit | code | punct | special |
|---|---|---|---|---|
| p1 L8 v | -0.147 (p<.001) | -0.115 (p<.001) | -0.138 (p<.001) | -0.04 (ns) |
| p1 L9 v | -0.149 (p<.001) | -0.202 (p<.001) | -0.241 (p<.001) | -0.16 (p=.07) |
| p2 L9 k | -0.115 (p<.001) | -0.064 (p=.008) | -0.063 (p=.005) | -0.05 (ns) |
| p2 L9 v | -0.145 (p<.001) | -0.127 (p=.001) | -0.137 (p<.001) | -0.19 (p=.02) |
| p1 L14 k/v | -0.03 / -0.01 (ns) | 0.00 (ns) | ns | +0.13 k (p=.002) |
| p1 L15 v | **+0.078 (p<.001)** | -0.048 (p=.003) | ns | +0.07 (p=.03) |
| p2 L15 v | **+0.126 (p<.001)** | -0.064 (p=.03) | ns | ns |

- The sign is the **opposite** of H3 at L8-9. Digits, code symbols and punctuation pull B3, and words pull B2.
- The effect survives inside one text, which rules out a text confound:
  - T4: digits vs that text's words at L9 v, -0.09 in p1 and -0.16 in p2.
  - T2: code symbols vs words at L9 v, -0.13 in p1. In p2 it is about 0, so in code the class effect disappears in pass 2.
- L14 v is **class-blind**: eta² is 0.008 in p1 and 0.020 in p2, and the mean sits about 0.45 for every class. This route is a fixed blend.
- The one route that does fit H3 is **L15 v for digits** (+0.08 in p1, +0.13 in p2; T4 within-text +0.06 and +0.14).

## 3. What actually drives routing: one "B2-ness" factor = content and novelty [M]
- **One factor dominates.** PC1 of the 96 LD routes explains 0.31 of the variance (PR 7.5). Its loadings are positive and near-uniform on every route at L6-11 and on k/v at L14-17, so a token's B2 preference is largely **one scalar per token**. The mean pairwise corr of the 4 streams within one (p,L) is 0.41.
- **PC1 by class:**

  | class | PC1 mean |
  |---|---|
  | content word | +3.67 |
  | special template | +3.26 |
  | digit | -0.39 |
  | function word | -1.33 |
  | punct | -3.08 |
  | code symbol | -3.44 |
  | whitespace/indent | -5.91 |

  The extremes are clear. Most B2: " sorted", " hash", " bucket", " collis", " addressing", " keys", <|content_text|>, <|message_user|>. Most B3: " <", indent spaces, "\n", ",", "(", " the", " a", " after".
- **Content vs function words on the same route:** p1 L9 v 0.647 vs 0.514, p1 L8 v 0.496 vs 0.400, p2 L15 v 0.406 vs 0.311.
- **Surprisal.**
  - Pooled Spearman rho(PC1, surprisal) = 0.21. Within texts it ranges from -0.22 (chat) to 0.57 (num).
  - Inside the word class rho is only 0.03, so the surprisal link mostly runs through lexical class. It is not a per-token difficulty gauge.
  - Per route, rho(w_B2, surprisal) is up to 0.47 (p1 L14 v) and 0.40 (p2 L14 v), but it is negative on mlp at L13-16 (-0.2 to -0.33).
- **Repetition (T5) is the clearest context effect.**
  - Setup: a 14-token span is repeated. Surprisal median is 1.77 nats on the first copy and 0.08 on the second.
  - The second copy shifts toward **B3** on 76% of the 96 routes. PC1 goes from +1.05 to -4.71, and the pooled w_B2 from 0.181 to 0.141.
  - The aligned per-route correlation between the two copies is only 0.23. So routing is **not** fixed by token identity, and context sets it.
  - The biggest shifts are on p2 L11 v and mlp (LD -1.47 and -1.69) and on p2 L9 v (-1.40).
  - Position is ruled out as a confound. In T1 prose rho(PC1, pos) = 0.06, and PC1 is 1.82 at positions 1-15 vs 2.44 at 25-38 [M]. The T2/T5/T6 position trends of -0.3 to -0.47 follow from content: indentation, repetition and the tail of a short text.
- **Massive dims do not do the routing.** Dims 2027/2230/378/1943 carry a median 4-43% of |LD| per route. The exception is L14 v, with 0.85 in p1 and 0.41 in p2, and that is the class-blind route. So the token-dependent routing lives in the non-massive part of the bank states, and the constant routes are set by the shared massive direction.

## 4. Controller keep and gain (median over tokens, pooled) [M]
keep = 1-tanh(F h) lies in [0,2] and gain = tanh(G h) in [-1,1]. r = |gain⊙m| / |keep⊙d|, and c = cos(controller output, d).
- **L6 is overwritten by the message.**

  | L6 stream | keep (p1 / p2) | gain | r |
  |---|---|---|---|
  | attn | 0.10 / 0.18 | 0.88-0.90 | 3.6 / 2.5 |
  | k | 0.06 / 0.04 | 0.96 | 5.9 / 6.5 |
  | v | 0.01 / 0.01 | 0.93 | 4.7 / 5.2 |
  | mlp | 1.25 / 1.30 | 0.88 | 1.4 / 1.3 |

  The L6 k stream is cos 0.08-0.14 to its own d. **In passes 1-2, the L6 attention streams are the previous pass's message, not B1.** The "restart from B1" of refmath §5 is nominal for L6 attention.
- **L7-17: keep greater than 1, and gain 0.1-0.9.** keep is 1.3-1.9 for attn and mlp, so the controller amplifies its own stream. The message is about 0.4-0.9x the stream, and c is 0.55-0.98.
- **k is the most message-heavy stream after L6.** k keep falls in pass 2 at L8-9 (p2 L8 0.43, L9 0.46), and r is 1.2-1.7 there. So the pass-2 keys at L7-11 lean on the previous pass. This matches the pass-2 rise in k/v w_B2.
- **Negative gain at p1 L14 v** (-0.39, |g| 0.41): pass 1 **subtracts** the bank message from the L14 value stream. In p2 the gain is +0.14. L17 attn has gain about 0.1, so its message is nearly unused (c 0.96-0.98).
- **The message share is flat across classes** (F2). For example p2 k r is word 1.62, punct 1.81, space 1.69, digit 1.14. Class changes **which** source is read more than **how much** message is admitted. Digits admit slightly less message on k (r 0.97 in p1 vs 1.30 for words).

## Verdict
**H3 REJECTED as stated.**
- The L8-9 k/v routes pull B2 **less** on digits, code symbols and punctuation, and more on content words: about -0.06 to -0.24 for non-words vs words, p<0.01 [M].
- L14 v is class-blind (eta² 0.01-0.02).
- Only L15 v matches H3, for digits (+0.08 in p1, +0.13 in p2, p<0.001).

**What holds instead.**
- One per-token "B2-ness" factor (31% of route variance) is high on content words and template tokens.
- It is low on whitespace, symbols and function words.
- It drops sharply on repeated, predictable spans (T5 second copy, 76% of routes shift to B3).

## Second-order implications
1. **Reading the two blocks.** On these texts, B2^(p-1) (L6-11) behaves like the place where a token's lexical/semantic content is still being worked on. B3^(p-1) behaves like a token-generic workspace or export, which every stream reads from L11 on and which mlp reads almost always. Context-predicted tokens stop pulling B2 [E interpretation, from §3].
2. **Per-token adaptive passes (links to H2).** The routing factor is a cheap per-token signal: 96 dot products on states that already exist. It moves strongly on repeated tokens. That makes it a candidate early-exit or "skip pass 2" feature, which is better grounded than raw pass deltas [E]. It needs a test of PC1 against the per-token KL of a pass-2 ablation.
3. **Constant routes can be folded.** Three groups need no per-token softmax:
   - routes with w_B2 = 0.000 on every token (L12-13 attn and v, L12 mlp, about 0.00x);
   - near-constant routes (sd < 0.01, for example L11 attn and L15 attn in p2);
   - the class-blind L14 v.

   A kernel can drop B2 from these messages, or use a fixed blend, so they read only B3. That saves 1 of 2 bank reads on about 8 of 48 routes per pass [E; check the max per-token deviation before folding, under the exactness ladder].
4. **L6 is the real hand-off point.** Pass p>=1 L6 attention runs almost entirely on m (keep 0.01-0.18). For pipelining passes across devices, the bank (B2,B3) must arrive before L6. No useful pass-p work can start on B1 alone [M on the keep values; E on the scheduling consequence].
5. **Drafter and serving distribution.** The chat and template text has the highest B2 pull (L9 v 0.64/0.78) and code the lowest (0.45/0.63). The bank traffic mix therefore differs by workload. Any feature compression of B2 for passes or rings should be evaluated on chat, not prose alone [E].
6. **Massive dims.** The token-specific routing comes from non-massive dims (§3). Per-tensor quantisation of the bank, which is dominated by dims 2027/2230/378 at 44-78% of the energy (loop-states.md), would mainly perturb the **token-dependent** routes. This reinforces H6's per-row-scale advice [E].
7. **Negative gain at p1 L14 v** means pass 1 actively cancels part of pass 0's state in that value stream. This is a concrete circuit to look at with the refmath §2 decomposition [M sign; E meaning].

## Caveats
- The sample is 6 short texts and 303 tokens. There are only 5 special tokens, and they are all in T3, so the special-class results are weak. The digit and code classes come mostly from T4/T2, which is why the within-text checks are given.
- The class labels are a heuristic: '+', '=', '-' count as code in T4, and digit splits count as digit. The function-word stoplist is hand-made.
- Surprisal comes from the final head on the traced y (CPU ref path), and the T2 code text is almost fully predicted (median 0.01 nats). The surprisal correlation is therefore weak evidence.
- The T5 repeat result rests on one 14-token span. Position is controlled only by T1 [M].
- PCA is over z-scored logit differences, so saturated routes (L12-13) add noise rather than signal.
