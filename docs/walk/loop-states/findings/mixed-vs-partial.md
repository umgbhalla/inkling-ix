# mixed-vs-partial (H5 + pilot caveat c1): are the DFlash2 drafters fed the right tensor?

Scripts (this folder): mixed_vs_partial.py (recompute AttnRes mixes, mix weights, ridge probes), drafter_feed.py (runs the published
drafters teacher-forced on traces with swapped features), mixed_vs_partial_summary.py (tables). Outputs: drafter_feed_incoai.json,
drafter_feed_redhat.json, mixed_vs_partial_out.json. Traces: Instruct, t1 prose 62 tok, t2 code 64, t3 chat 64, t4 num 64, t5 rep 39, t6 test16+BOS 16 [M].
Token 0 (BOS) dropped from all statistics. CPU only, numpy, E-cores.

## 1. Verdicts
- **c1: SETTLED, drafters are fed the right tensor [S + M].** Every upstream runtime captures the AttnRes *block partial* before visit k, and
  the final normed y as id 48. engine/Drafter.swift + Engine.swift and ref/ixref/dflash2.py + model.py feed exactly that. Swapping in the
  mixed stream lowers acceptance for both drafters (section 3). ref/README.md's "residual stream" for partial_in/out is a naming slip only.
- **H5 (mixed stream is the better tap): REJECTED for the published drafters, MIXED as a retraining idea.** At the three incoai taps the q-stream
  mix is the partial's direction (cos 0.976-0.998 [M]) at a fixed rms of about 0.9, so the probes show almost no gain (y R2 0.181 vs 0.177).
  Mixed differs in direction only for the L17-p2 k/v streams and the L23 input. A retrained drafter has little to gain from q mixes [E].

## 2. Upstream sources: what the drafters were trained on [S]
| source | capture rule | consequence |
|---|---|---|
| sglang main models/inkling2.py | `_capture(captures, step_id, state)` runs before each visit: `captures.append(state.partial.to(bf16))`; the last id must equal num_visits = "post-final-norm hidden state" | id k = partial_in(k) = partial_out(k-1) |
| vLLM main models/inkling2/nvidia/loop.py | `if visit in aux_hidden_state_layers: aux.append(stack[num_blocks].clone())` runs before `_run_layer`; returns `[*aux, out]`, where out = final-normed mix; stack[0] = embed_norm(embed) | same as sglang; id 0 = normed x0 |
| HF transformers models/inkling2/modeling_inkling2.py | the decoder layer returns `residual + mlp`, where residual is the attention output alone at a block boundary (partial restarts) and block_states holds earlier blocks; hidden_states are recorded on layer outputs | "hidden state" of a layer = block partial, never the mixed stream |
| incoai config.json | `dflash_config.target_layer_ids [5, 23, 41, 48]`; patch sglang_inkling_dflash2.py: "Both drafts use native post-residual visit features and final norm" (it reuses set_dspark_layers_to_capture) | partial before visits 5, 23, 41 + y = engine taps after 4/22/40 |
| TML's own bundled DSpark MTP (thinkingmachines/Inkling-2-Mini config.json, mtp_config) | `target_layer_ids [5, 23, 41, 48]` | the first-party design uses the same partial taps as incoai, which is why incoai looks "native" |
| RedHatAI card + config | speculators.train `--target-layer-ids 0 41 42 47 48`, hidden states from a vLLM endpoint (`--on-missing generate --vllm-endpoint`), vLLM 0.34.1rc1, verifier thinkingmachines/Inkling-2-Mini rev c9d0283 | vLLM semantics: x0 (normed), out40, out41 = B3^2, out46, y = engine taps [-1, 40, 41, 46] + y |
| HF API | thinkingmachines/Inkling-2-Mini is `finetune of Inkling-2-Mini-Base`, i.e. the Instruct checkpoint | both drafters were trained against Instruct, the checkpoint traced here |

Engine check: Engine.swift:1270 keeps slot(0) after embedNorm for tap -1 (normed x0) and keeps slot(partial) after visit v for taps[v]. That is the
partial, the same tensor as vLLM/sglang. Pilot caveat c2 (RedHat id mapping, normed x0) is settled as well [S].
Residual risk [E]: the engine stores f32 features while upstream captures them in bf16. That only adds rounding noise.

## 3. Decisive test: run the drafters on swapped features [M]
drafter_feed.py runs the real weights: incoai (downloaded, 990 MB) and RedHat (local). RedHat uses Shape.redhat from Drafter.swift: 3 layers,
24 heads, theta 1e6, raw embeddings, slot 0 guesses, no softcap. Batched and per-anchor paths match exactly (max diff 0).
For each anchor n: context = features of tokens < n, then 7 greedy guesses (top-16 + selector).
rg = mean leading run of guesses equal to the target's greedy token on the true prefix (g[m] = argmax logits(y[m-1]); later slots also need
text = greedy). rt = run vs the text tokens. g1/g2/g3 = per-slot agreement with g. Pooled over 299 anchors, weighted by anchors.

| feed | incoai rg | rt | g1 | g2 | RedHat rg | rt | g1 | g2 |
|---|---|---|---|---|---|---|---|---|
| **partial (upstream)** | **1.865** | **1.714** | **0.721** | **0.511** | **2.010** | **1.808** | **0.724** | **0.532** |
| mixed q, pre-controller | 1.805 | 1.566 | 0.694 | 0.483 | 1.576 | 1.397 | 0.660 | 0.453 |
| traced attn in_q (post-controller) | 1.838 | 1.677 | 0.700 | 0.497 | 1.717 | 1.515 | 0.700 | 0.491 |
| mixed q rescaled to partial rms | 1.828 | 1.707 | 0.704 | 0.508 | 1.936 | 1.731 | 0.714 | 0.508 |
| off by one visit (incoai: after 5/23/41; RH: after 39/40/45) | 1.707 | 1.498 | 0.697 | 0.481 | 1.906 | 1.663 | 0.731 | 0.505 |
| y only (taps zeroed) | 0.313 | 0.253 | 0.279 | 0.079 | 0.209 | 0.195 | 0.175 | 0.103 |

rg per text (t1..t6), partial vs mixed q: incoai 0.77/4.45/1.26/1.47/1.43/0.71 vs 0.65/4.45/1.13/1.40/1.54/0.50.
RedHat 0.73/4.66/1.37/1.77/1.35/1.36 vs 0.63/3.63/0.82/1.37/1.57/0.79.
Partial is better than mixed on 4/6 texts for incoai and 5/6 for RedHat. The exception both times is t5, the repeated-span text with 39 tokens.
- Partial is the best feed for both drafters [M]. The loss from mixing is -3% rg for incoai and -22% for RedHat. Rescaling the mix back to the partial rms
  recovers most of it (-2% / -4%), so mostly the **scale** is what moves off-distribution (mix rms 0.67-0.96 vs partial 1.9-6.0 [M]), not the direction.
- Without taps acceptance collapses: rg 0.31 / 0.21. The taps carry about 83-90% of the drafter's run length [M]. The drafters really read them.
- Off-by-one costs -8% (incoai) and -5% (RedHat). It is a weak index check because neighbouring partials share most of their content
  (inside a block the partial changes by one layer's A+F). This offline harness cannot prove the index; the upstream code does [S].
- Absolute rg is about 2 on short teacher-forced snippets. That is not comparable with the engine's 4.18/4.61 tok/check: short contexts,
  a non-greedy text prefix, and rg counts accepted guesses only, excluding the bonus token.

## 4. The mixed streams themselves [M] (medians over tokens; one value per text t1..t6 where given)
Check: the recomputed pre-controller mix equals the trace in_q/in_k/in_v exactly where there is no controller (visits 5, 42, 47: rel 0.000).
At visits 23 and 41 the controller (bank message) moves the stream by rel 0.44-0.72 (cos 0.70-0.96).

| visit (layer) | mix weights (x0, B1, [B2, B3], partial), q stream | cos(mix_q, partial) | cos(mix_v, partial) | k/v notes |
|---|---|---|---|---|
| 5 (L5) | 0.19 / 0.81 | 0.976-0.983 | 0.990-0.997 | k 0.73 on partial |
| 23 (L11 p1) | 0.007 / 0.056 / 0.936 | 0.997-0.998 | 0.988-0.997 | all streams are about the partial |
| 41 (L17 p2) | 0.02 / 0.06 / 0.09 (B2^2) / 0.82 | 0.989-0.992 | **0.42-0.65** | v: x0 0.22-0.26, B1 0.40-0.52, partial 0.15-0.22; k: B1 0.30-0.35, partial 0.36 |
| 42 (L18, coda in) | 0.02 / 0.06 / 0.41 (B2^2) / 0.49 (B3^2) | 0.75-0.82 | (local: one stream) | |
| 47 (L23) | 0.008 / 0.02 / 0.02 / **0.81 (B3^2)** / 0.13 (coda partial) | **0.24-0.40** | 0.06-0.12 | v is x0 (cos 0.995-0.998, weight 0.89-0.93) |

Probes (dual ridge, per-dim z-score, leave-one-text-out over 6 texts, lambda by inner LOTO; 168 candidate tokens for retrieval).
Mean over texts: y R2 for P5/M5q 0.098/0.103, P23/M23q 0.065/0.067, P41/M41q 0.197/0.205, P47/M47q 0.306/0.228, P42/M42q 0.204/0.193.
Stacks: incoai partial vs mixed 0.177 vs 0.181, RedHat 0.262 vs 0.216. tok+1 retrieval: inc 0.168 vs 0.165, RH 0.203 vs 0.187, y alone 0.228.
tok+2..4 retrieval is 0.01-0.08 for every feature, near chance at n about 300. The probe has no power beyond t+1.
Probe verdict: mixed is within noise at the incoai taps (+0.004 R2) and worse at the RedHat late taps (P47 0.306 vs M47q 0.228). That agrees with the drafter test.

## 5. Why the partial is the natural tap (interpretation [E], backed by the weights above)
- At the incoai taps the model's own q-mix puts 0.81-0.94 of its weight on the partial. The mix is the partial, renormalised, plus a little x0/B1, so
  a drafter loses nothing by reading the partial. The partial is also the tensor every runtime already holds in one buffer (stack[num_blocks]).
  The mix is a per-stream softmax over all blocks (3 streams at global layers, controller-modified in passes 1-2), so capturing it costs more.
- The block partial is a "delta" state: tap23/tap41 exclude x0 and the prelude, so the parts the fc sees are near-orthogonal (drafter-taps PR 4.06/5).
  A mixed tap would put shared x0/B1 content into several parts. RedHat makes x0 an explicit part instead, which is the cleaner design.
- The visits where the mix really differs from the partial are where the model *reads other blocks*: L17-p2 v (x0+B1) and L23 (reads B3^2 at 0.81).
  RedHat already holds B3^2 (id 42) and x0 (id 0), so a mixed L23 tap would duplicate parts it already has. That fits RedHat losing the most when mixed.

## 6. Second-order implications
1. **Feature-scale contract.** Both drafters are sensitive to the absolute scale of the partials: the mix at the wrong rms costs up to -22%, and rescaling fixes most of it.
   Any engine change that rescales a partial (folded constants, a moved block boundary, int8 per-tensor scales; see precision.md) silently
   costs acceptance. Tests should pin tap rms, not only token output. Pre-normalising parts would need a retrain.
2. **Do not tap the controller-modified stream.** Traced in_q at 23/41 (post-controller) is worse than the partial for both drafters. The bank message is
   pass-specific noise from the drafter's view.
3. **Cheaper capture for batching.** The partial is a plain copy (no recompute), already bf16 upstream. Storing the ring in bf16 matches training,
   and f32 is unnecessary [E]: it halves the 31-36 MiB/seq ring in drafter-taps.md.
4. **Retrain ideas, ranked [E]:** (a) mixed L23 v is just x0 (cos 0.997), so no gain. (b) A tap of the L17-p2 k/v mix would carry x0/B1-weighted
   context the partials lack (cos to partial 0.42-0.65); it is the only mixed tensor that might add information, and only incoai lacks x0.
   Test incoai + x0 first (no retrain is possible; the probe shows +0.000 R2 for x0+partials). (c) B3^2 read share 0.81 at L23 confirms B3^2
   (RedHat id 42) as the most decision-relevant handoff, consistent with rotation/l17-export.
5. **"Hidden state" in drafter configs means the block partial (sglang/vLLM/HF), not a full residual.** Any new drafter or EAGLE-3 head
   for Inkling must use the same convention, or a feature-swap check like drafter_feed.py should catch it (cost about 2 min CPU per drafter per text).

## 7. Caveats
- n = 6 short texts (299 anchors). Per-text rg is noisy (t5 favours mixed for both drafters). Directions agree, but the incoai gap (-3%) is within
  text-to-text spread. The RedHat gap (-22%) holds on 5/6 texts.
- Teacher-forced harness, greedy selector, no rejection sampling, tiny contexts (< 64) versus training at 16k. Absolute numbers are not engine acceptance.
- incoai weights were downloaded to /tmp/mvp_inc (990 MB, deleted after the run). RedHat has no reference in ref/, so drafter_feed.py's RedHat
  path follows Drafter.swift Shape.redhat [S]. Its plausible acceptance (g1 0.72, rg 2.0 = incoai level) supports the port, but it is not verified against the engine.
- Ridge probes are underpowered (d 2304-11520 vs n about 300). They support only coarse statements.
