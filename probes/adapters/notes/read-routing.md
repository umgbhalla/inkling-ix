# read-routing: choosing or mixing adapters at run time

Labels: [M] measured now, [S] source with URL, [E] estimate with arithmetic. arXiv papers were read as PDF text (main parts and tables, not every appendix). No model was run.

## Short answer

1. Pick one adapter per chat, by harness. Key every cached KV entry by (adapter content hash, scale, tokens). This is exact and simple.
2. Do not reuse KV across adapters by default. It runs, it looks fine, and it is wrong. llama.cpp shipped this bug more than once.
3. Changing adapter mid-chat means reading the chat again. At 636 tokens/s that is 31 s for 20k tokens and 157 s for 100k tokens [E: 20000/636, 100000/636].
4. Reuse of the old KV is a quality trade, not a free win. Published losses: about 0 to 7 points.
5. aLoRA keeps the cache exactly, but it must be trained that way. The six harness adapters are plain LoRA (`alora_invocation_tokens: null` in the opencode config [M]).
6. Learned gates and text-to-LoRA need training. No checkpoint of either for this model was found in these searches.

## Facts about our model that change the picture

- Each of the six adapters: 192 tensors, 13,369,344 parameters, F32, 53,477,376 bytes of tensor data [M: safetensors headers, script read-routing-shapes.py]. All six: 321 MB as F32, 160 MB as 16-bit [E: 6 x 53.48; half]. All can stay loaded.
- Work per token for one adapter: 32 x 17,408 = 557,056 multiply-adds per layer run, x 48 runs = 26.7 M [E]. 17,408 = sum of in + out sizes over q, k, v, o from the shapes [M]. The arithmetic is small. Extra GPU dispatches are the likely cost, not measured.
- A gate that blends N adapters costs N times that. A gate that picks one costs one, plus the gate.
- KV that lives long: 8 global slots of 48 (layer 5, layers 11 and 17 three times each, layer 23) = 32 KiB per token at 16 bits [project spec refmath.md section 7]. The other 40 slots are local windows of 1024 tokens.
- So, after a switch without re-reading, stale KV in the 40 local slots is gone after about 1024 new tokens. Stale KV in the 8 global slots stays for the whole chat [E, from the window size]. No paper found tests this case.
- The short convolutions keep the last 3 raw k and v inputs per slot, plus attention and MLP streams. This state also depends on the adapter. It must be saved and keyed together with the KV.
- K is clipped and V is normalised after the LoRA is added (spec L11, L12). "Base cache + low-rank cache" therefore cannot be added after those steps. The un-normalised base value must be stored, and clip and norm redone at read time.
- Loop layers 6 to 17 use the same LoRA in all three passes. A separate scale per pass is possible without new weights. No source found on it; it is an untested idea.
- The spec's prefix cache (F-PREFIX, spec/03-features.md) is a "radix tree keyed by tokens". It has no adapter key in that line. It needs one before adapters are switched.

## What happens to KV when the adapter changes

| Way | Exact? | Cost | Needs training? | Source |
|---|---|---|---|---|
| Key by adapter, re-read on a miss | yes | full prefill on switch | no | vLLM, llama.cpp |
| Reuse old KV as is | no | near zero | no | 2609.17109, 2609.34054 |
| Recompute some layers | no | partial | no (calibration) | 2609.30884 |
| Base cache + low-rank cache per adapter | no, near | low-rank work, memory | no (PReCache) | 2602.01053, 2609.34054, 2604.06370 |
| Final-block-only adapter, closed form migration | yes, in exact arithmetic | very low | yes, adapter only in last block | 2611.31105 |
| aLoRA | yes, up to the invocation point | only new tokens | yes | 2504.12397, 2512.17910 |

Details:
- Reuse of base KV by plain LoRA, Qwen3-1.7B, rank 16 on q/k/v/o [S https://arxiv.org/abs/2609.17109]: GSM8K 54.4 to 49.8 (-4.6, CI -8.8 to -0.4); second seed -0.8 (CI crosses 0); QA -6.6 F1 at 2K and -4.5 at 8K (the 8K CI touches 0); +0.3 at 700 tokens. First token at 8K: 486 to 30 ms, excluding the one-time base prefill. This is base to adapter, not adapter to adapter.
- Adapter to adapter, multi-agent [S https://arxiv.org/abs/2609.34054]: full reuse loses 3.35 to 5.68 points (3.48 and 3.57 on Llama-3.1-8B; 3.35 and 5.68 on Ministral-8B). ReBaseShared loses 0.42 to 2.60. The abstract states 1.1 on average.
- Old version of the same adapter [S https://arxiv.org/abs/2609.30884]: at 32 updates apart, stale KV erased 4.04 of a 4.95 point gain. Updates to v, or q+v, hurt most. Our adapters change v in every layer.
- LRAgent [S https://arxiv.org/abs/2602.01053]: across agents, base cache similarity 0.973 / 0.953, adapter output similarity 0.054 / 0.023. The adapter part is what differs. Its adapters are on q and v only; ours are on q, k, v, o.
- LiveLoRA [S https://arxiv.org/abs/2611.31105]: exact, but adapters sit only in the final block. Our adapters touch all 24 layers, so it does not apply.

## aLoRA

- Weights change only from the invocation tokens on. Base KV before that point is identical, proved as Proposition 1 [S https://arxiv.org/abs/2504.12397].
- vLLM fork: up to 58x end-to-end, over 100x first token, against LoRA without reuse [S https://arxiv.org/abs/2512.17910]. These are best cases with long prompts.
- Main vLLM: PR 19710 closed, not merged [S https://github.com/vllm-project/vllm/pull/19710]. Since PR 60225 (merged 2026-10-09) it rejects aLoRA files, because it had applied them to all tokens [S https://github.com/vllm-project/vllm/pull/60225].
- llama.cpp supports it: it scans for the last invocation string, reads earlier tokens with scale 0, and allows one aLoRA per request [S https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp, master at 6876fbd].
- Turning a plain LoRA on late is NOT aLoRA. It is the "reuse base KV" row above, with its losses.

## Multi-LoRA servers

- S-LoRA: adapters in main memory, active ones on the GPU, low-rank part computed apart. Its own ablation: with ONE adapter merging wins; with more than 2 merging loses because of the switch time [S https://arxiv.org/abs/2311.03285].
- Punica: 12x throughput against other servers on a cluster, +2 ms per token [S https://arxiv.org/abs/2310.18547]. The gain comes from batching many users. We run one chat at a time, so it does not transfer. +2 ms would take 13.9 ms per token to 15.9 ms, 72 to 63 tokens/s [E: 1000/72 = 13.9; 1000/15.9 = 63]; this only shows scale, the hardware differs.
- The pi adapter card reports about 20% speed loss for runtime LoRA in vLLM, and says a merged checkpoint avoids it [S https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted].
- vLLM puts the LoRA name and path in every prefix-cache block hash [S https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_utils.py]. Weights are not in the hash. We should hash file content.
- A 2026 study of 62 multi-LoRA serving papers says headline gains cannot be ordered: "vLLM" as a baseline meant five different things [S https://arxiv.org/abs/2611.35270].

## llama.cpp: scales and cache bugs

- Per-request `lora: [{id, scale}]` since PR 10994; different settings are not batched together [S https://github.com/ggml-org/llama.cpp/pull/10994].
- Issue 26207: KV reused across adapters, no log line. Closed as not planned [S https://github.com/ggml-org/llama.cpp/issues/26207].
- Issue 30366: after a global scale change, 46 of 47 prompt tokens came from the old KV and the text was wrong. Reported on Mac arm64, closed as completed [S https://github.com/ggml-org/llama.cpp/issues/30366].
- RAM cache: a third-party test got 10 wrong answers of 10 on b11514 [S https://homelabpostmortem.com/2026/10/09/llama-server-prompt-cache-restores-kv-from-another-lora-scale/].
- PR 32434 is titled "slot_sched: fix lora and recurrent" and was merged [S https://github.com/ggml-org/llama.cpp/pull/32434]. Current master compares the request with the LoRA settings stored with the prompt, and clears on a change unless only aLoRA is involved (read in source; not run).
- Issue 28674: `--lora-init-without-apply` left scale 1.0, and `"lora": []` did not turn adapters off. Closed as not planned. Test that "off" is really off [S https://github.com/ggml-org/llama.cpp/issues/28674].

## Gates and mixtures

- X-LoRA: scales per token and per layer from hidden states. Two forward passes per step and two KV caches [S https://arxiv.org/abs/2402.07148]. Roughly half speed for us [E: 2 passes].
- LoRA-Flow: a small gate per layer, trained on 200 examples, about 0.2% of a LoRA's parameters. MGSM average 37.6 against 28.7 (fixed LoRA-Hub weights) and 33.6 (task LoRA alone). Per layer 37.6, per step 35.5, per module 35.6 [S https://arxiv.org/abs/2402.11455]. One pass, but all adapters are computed.
- MoLE: a trained gate in each layer; layer and block level beat whole-network and per-matrix gates [S https://arxiv.org/abs/2404.13628].
- PHATGOOSE: a sigmoid gate trained after each adapter, then per-token top-k. T5 models. With 166 experts it is far from the oracle: 35.6 against 45.5 on BBH [S https://arxiv.org/abs/2402.05859].
- MoLoRA: per-token pick with a learned router. Claims Qwen3-1.7B beats Qwen3-8B on four tests [S https://arxiv.org/abs/2603.15965]. Strong claim from one paper; most of its tables are speed tests.
- KV under a per-token gate stays valid while the gate depends only on the past: each token's KV was made once with its own mix. Changing the gate, the adapter set or the scales by hand makes old KV stale.

## Switching inside an agent run

SLAaaT [S https://arxiv.org/abs/2608.17034], Qwen3.6-35B-A3B, synthetic tasks, passes of 200: model picks the adapter 116; rule by file extension 101; base 64; subagent 59; token-level Arrow 43; one fused adapter 0. On the hardest cell (both skills, of 50): rule 8, model 4, fused 0. A single author, 50 tasks per cell, made-up languages. The paper points to aLoRA for KV reuse; it does not report its own KV handling in the text read.

Against that, the Qwen3.8 super-adapter shows a static merge can work on real harnesses: with thinking off, specialists beat it on 4 of 6 pairs; with thinking on, it beats base on 5 of 6 [S https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter]. No run-time router was compared there.

The harness is known from the request. A rule needs no model and makes no routing error. A learned router has nothing to win for "which harness".

## LoRA from text

- Text-to-LoRA: one pass from a task description. Average over 10 unseen tasks is above the plain base, but it does not close the gap to task-specific LoRAs (the paper says so) [S https://arxiv.org/abs/2506.06105].
- SHINE: MS MARCO F1 55.6 against 69.4 with the text in context and 23.2 without; 0.3 s to make the adapter [S https://arxiv.org/abs/2602.06358].
- LatentSkill: skill text to LoRA, Qwen3-8B. ALFWorld unseen 69.4 against 56.0 with the skill in the prompt; 63.9% fewer prefill tokens on average [S https://arxiv.org/abs/2606.06087]. The closest idea to "OpenCode's rules as an adapter".
- Doc-to-LoRA follow-up: loses accuracy against in-context text, and more documents interfere [S https://arxiv.org/abs/2611.30825].
- Each hypernetwork is trained for one base model. None found for ours. A new adapter per skill also makes the old KV stale.

## What to build, in order

1. Cache key = hash of adapter bytes + scale + tokens. Include conv state and loop state. Also key the SSD copy.
2. Adapter chosen per chat by model name (for example inkling-opencode, inkling-pi). Keep all six loaded.
3. Tests: (a) A, then B, same prompt, equals cold B bit for bit; (b) scale 0 equals no adapter; (c) A, B, A returns A's own cache; (d) same file name with new bytes misses.
4. Runtime LoRA first; a merged file only if speed loss is measured as large. Merging into 4-bit or 8-bit weights adds a rounding step, which must be checked.
5. Experiment, cheap: same chat, four arms: cold B; B on A's KV; B on A's KV with the last 1024 tokens re-read; B on base KV. Measure next-token KL and top-1 agreement at 1, 256, 1024 and 4096 new tokens. Re-reading 1024 tokens takes 1.6 s [E: 1024/636]. Arm 3 is approximate: its hidden states still see stale global KV.
6. Only if 5 shows a small loss: offer fast switching as an opt-in, labelled approximate.

## Not found

- Any test of KV reuse across adapters on a looped model, or one with sliding windows plus short convolutions.
- Any aLoRA, gate or hypernetwork checkpoint for this model.
- Any run-time router compared with a static merge on real coding harnesses.
- Any Apple GPU measurement of runtime LoRA cost for this model.
