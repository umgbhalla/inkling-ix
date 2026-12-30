# Why it is built this way: choices, second-order effects, what this repo found

A brief compiled from the repo's own notes and the sources they cite. Tags:
- **[S]** has a primary source.
- **[S-weak]** is the repo's own explanation, without a checked source.
- **[E]** is inference.
- **[M]** was measured in this repo.

Paths are repo-relative. Where TML gives no reason, this page says so.

| Choice | Why (source) | Second-order effects | Found here |
|---|---|---|---|
| **AttnRes depth mix**: softmax over rms-normalized blocks (embedding, 6-layer sums) plus the open partial, learned queries | Lineage: Kimi AttnRes, arXiv 2603.15031, cited by Goodfire (probes/results/GF.md) [S]. TML's own reason is not in the repo. | Every layer input is an exact linear split over stored blocks, which helps interpretability (refmath §2) [S]. SGLang refuses pipeline parallelism for it (refsrc/sglang/inkling2.py:404) [S]. It means many small launches: 94 depth-mix launches per token in llama.cpp, 5-21% of prefill [S]. The outlier coordinate d2027 breaks fp16 and per-tensor activation scales (docs/research/traps.md) [S]. | The weight on x0 stays 0.12 to 0.43 through layers 1-4 [M]. Threading the depth mix, controllers and router took 32.4 → 53.3 tok/s (docs/EXPERIMENTS.md) [M]. |
| **Loop**: L6-17 ×3, each pass restarts from the prelude, messages with keep/gain controllers | Looping the middle 12 beat looping the last 12 on 27/28 evals, a 1.51-1.91× compute-equivalent gain. The message gate starts closed, so the looped model starts identical to the plain one (TML news, via docs/research/notes/tml-primary.md) [S]. No source explains the restart [E: keeps every pass in the same input distribution]. | Dense weights are read 48× per token, 2.73 GB/token (spec/01). There are 48 KV layers. KV sharing across passes is lossy (Ouro GSM8K → 0, traps.md) [S]. Prefix-cache keys must include the pass configuration. | Later passes are message-driven: keep 0.15 to 0.26 at L6 ([14-full-pass](14-full-pass.md)) [M]. Expert re-pick across passes is 61.6% (REAL-ACTIVATIONS.md) [M]. Batching loop passes of different tokens was slower, 65-68 vs 71 tok/s [M]. |
| **Local/global 5:1, window 1024, no RoPE, per-token rel bias, log-length τ** | The same numbers as Gemma 3 (2503.19786). Beyond 1024 tokens it is effectively NoPE, as in Cohere and Llama 4; τ resembles Llama 4's temperature scaling ([06-local-global](06-local-global.md)) [S2/S-weak]. | KV at 1M tokens is about 31 vs 183 GiB [E]. Global KV reads equal weight reads near 175K context (spec/14) [E]. Far keys are order-free, which enables an exact near/far split and the 2-bit SRFT KV codec (arXiv 2611.29092) [S]. τ = 1 below 8K. | Bias bound max‖proj[:,δ]‖ = 2.001, so |score| ≤ 61.3τ (spec/14) [M]. Long-context attention 46 → 22 ms per token at 65K [M]. |
| **Short convs**: 4-tap static k/v on local layers, dynamic on global, plus attn_sconv and mlp_sconv | No source [E: a cheap local position and n-gram signal given no RoPE]. | Conv state is about 1.83 MiB per sequence. It cannot be trimmed like KV for speculative decoding (traps.md TRAP-62), and tree verify needs path-only conv (LoopSeer 2612.10513) [S]. Packed sequences leak through the PyTorch dynamic conv (HF PR #51986) [S]. Goodfire's o_w are post-conv, so they mix 4 tokens [S]. | The fused wo+conv kernel saves 0.10-0.17 ms per check [M]. |
| **L2 clips on q/k/r, rms on v** | The repo's reading is training stability [S-weak]. Not tied to a paper. | Hard bounds |q·k|/√128 ≤ 45.25τ and |v_c| ≤ 11.32. These make softmax with a bounded max and no rescale possible, and fp16 P·V in fast mode (spec/14) [S]. | At layer 0, q and k are never clipped, while r is clipped on 117/168 head vectors ([07-clips](07-clips.md)) [M]. |
| **Gated output, input-dependent sink** | Qwen gated attention (2025), StreamingLLM, "softmax off by one" and gpt-oss sinks, listed from memory ([05](05-rel-sink-gate.md)) [S-weak]. | The sink is a zero-value key folded into the softmax denominator, proved in Lean as `sink_is_a_key` (spec/21) [S]. Exact patterns can be recovered from 8 bytes per (t,h). | On "_mat", 13 of 24 heads keep under 0.25 [M]. Running the gate projection beside attention took 73.4 → 75.8 tok/s [M]. |
| **MoE 128 top-8**: sigmoid router, bias used only for selection, route_scale 8, capped SwiGLU 4/25 | Pruned 384 → 128 experts in midtraining, then healed (TML) [S]. The bias is load balancing [S-weak; DeepSeek-V3-style balancing without an auxiliary loss is not cited, E]. The caps bound |act| ≤ 100γ [E]. SGLang's static activation scale relies on that bound (spec/13) [S]. | 8 neighbouring tokens touch 28.8 distinct experts, against 51.6 for random routing, which makes verify and batching cheap [M]. Near-ties make batch-1 and batch-4 runs differ (KLD 0.0034); the renorm can underflow to NaN (traps.md) [S]. Expert parallelism is the cluster lever. | Experts take 54% of GPU time in an 8-token check [M]. Skipping zero inputs would save at most 12.7% of bytes, so it was dropped [M]. |
| **NVFP4 L0-19, MXFP8 L20-23, activation quantization** | Trained this way: NVFP4 forward, Four Over Six, per-token outer scales chosen to be "batch-invariant, no causality leak". The last 1/6 of layers are MXFP8 (TML 4-bit blog) [S]. No source explains why the last layers are 8-bit. | The W4A4 path is the trained function, so bf16 activations are lossy (TRAP-27). It is chaotic: a last-bit change flips 4-bit codes and hidden states drift about 25% over 48 visits (TRAP-26) [S]. Exactness therefore needs fixed reduction trees. | Expert codes carry 3.97 bits of entropy, so lossless compression gains nothing [M]. Changing only the order of additions moves KL by 0.019 [M]. The exact integer expert sum fits in 64 bits, proved in Lean (spec/19) [S]. |
| **Softcap 30, untied embed/unembed, embed_norm** | No source [E: Gemma-style softcap]. | The softcap is monotone, so argmax and screening are unchanged. Untied means a 0.926 GB unembed read per token, which is why the certified 5-bit head screen pays (0.30 GB) [M]. Layer 0 depends only on the token id, so it is precomputed as a 3.4 GB table (2402.13388) [M]. | Raw embedding rows have rms ≈ 1.000, so embed_norm's gain does nearly all the work [M]. |

## Cautions
- Goodfire's checkpoint is not named and is likely Instruct, so its findings are unconfirmed for Base (GF.md).
- `refsrc/sglang/inkling2.py` is a damaged copy (refmath header).
- The history tables in chapters 05 and 06 mark which claims were read in the paper and which come from search summaries.

## References the repo cites
- **Goodfire, interpreting Inkling-2-Mini:** https://www.goodfire.com/research/interpreting-inkling-2-mini
- **TML:**
  - https://thinkingmachines.ai/news/inkling-2-mini/
  - https://thinkingmachines.ai/news/inkling-2-mini-base/
  - https://thinkingmachines.ai/blog/end-to-end-4-bit-training/
  - model cards for inkling-2-mini-base and tml-d24-varloop-research
- **HF transformers** modular_inkling2_loop @8baeebb3 (gate L173-190, messages L193-217, schedule L496-589): https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/models/inkling2_loop/modular_inkling2_loop.py ; HF blog https://huggingface.co/blog/inkling2mini
- **SGLang** PR #51926. **llama.cpp** conversion/inkling2.py @7eac9b58, #32704, #32768
- **Raschka:** https://sebastianraschka.com/blog/2026/inkling-2-mini-base-looped-transformer.html
- **nnsight / NDIF:**
  - https://nnsight.net/blog/2026/11/20/opening-the-box-of-inkling-2-mini-using-nnsight-ndif/
  - https://ndif.us/looped-lens-challenge/
- **Papers:**
  - Kimi AttnRes 2603.15031
  - LoopSeer 2612.10513
  - 2-bit SRFT KV 2611.29092
  - one-loop inference 2611.37142
  - looped-KV 2607.15456, 2611.04137, 2610.02383, 2611.39694
  - layer-0 precompute 2402.13388
  - Gemma 3 2503.19786, Sparse Transformer 1904.10509, Generating Wikipedia 1801.10198
