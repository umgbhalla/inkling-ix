# LoRA on looped transformers: one adapter for all passes, or per pass?

Date 2026-12-23. Every number is [S] (source) unless marked [M] or [E]. The papers were read in PDF text at the relevant sections, not cover to cover.

## Verdict on novelty
Per-pass adapter strength is NOT new as an idea. It is published as a trained part of the adapter in at least four places
(RD-ViT, CoReLoop, Looped-Qwen, Loop Dropout ablation). On/off per loop at inference is also published (Loop Dropout, Jin et al.).
On Inkling-2-Mini itself, per-visit strength is shipped for a refusal ablation file, not for a LoRA.
NOT FOUND: a post-hoc sweep of per-pass strength (for example 0,0,1 or 0.5,1,1.5) on an already trained Inkling-2 LoRA,
or a merge of several LoRAs with per-pass weights. That narrow experiment looks new. "Not found" is not proof of absence.

## What exists
1. Relaxed Recursive Transformers, https://arxiv.org/abs/2410.20672 : different LoRA per loop on tied layers; trained.
2. How to Loop Your Transformer, https://arxiv.org/abs/2610.40325 : Loop LoRA (own low-rank part per loop), Loop Matrix (learned L x L mix of the parts, so per-loop coefficients), Loop Softmax. Trained from scratch, dense, up to 1B. Small gain at L=2, clearer at 4 and 8.
3. RD-ViT, https://arxiv.org/abs/2605.03999 : shared A and B, a per-loop rank-r scale vector s_t. Vision, 2.6M parameters. Removing it costs 0.2 points Dice (one ablation, tiny).
4. CoReLoop, https://arxiv.org/abs/2609.19818 : shared rank-8 factors, a learned scalar per step, LoRA off on pass 1. Audio deepfake detector.
5. Looped-Qwen3.8-27B, https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B : "pass-gated rank-16 LoRA". Formula in a third-party engine doc, https://github.com/Wallawalla47/Infernix/blob/main/docs/looped-qwen.md : W x + 2 B diag(1 + pass_delta + rem_delta) A x. The engine stores A once and folds the gate into B per visit.
6. Loop Dropout, https://arxiv.org/abs/2609.34218 (v3), Ouro-1.4B, 4 loops, shared rank-16 LoRA:
   - adapter on in one loop only: loss drop 11.9 / 19.1 / 26.5 / 32.4 percent for loops 1..4.
   - but GSM8K generation with one loop on: 0.03 / 0.30 / 2.63 / 6.07 percent, against 85.34 with all loops on. A better loss did not mean usable output.
   - with Loop Dropout training: 1.31 / 64.72 / 86.23 / 86.18.
   - learned per-loop gates, no dropout: 79.4 and 80.1 at two learning rates, plain LoRA 80.6 and 78.1 (2 seeds). Mixed.
   - separate adapter per loop, rank 16: 84.94 GSM8K, 37.33 MATH-500; shared: 85.34, 38.87. No gain from four times the parameters.
7. Trading Loops for Layers, https://arxiv.org/abs/2612.26865 , Huginn-3.5B, equal parameter count, after fusing: per-step minus shared = -0.4 / +0.3 / +2.9 points at 4 / 8 / 12 steps. At few steps, shared is as good.
8. Closing the Loop, https://arxiv.org/abs/2610.00673 , looped Qwen3-1.7B: separate rank-32 LoRA per step stays within two points of shared, neither consistently ahead.
9. Transformers Stop Thinking Too Early, https://arxiv.org/abs/2609.36585 , Ouro-1.4B: a LoRA trained for loop 1 only reaches about 25 lines; every-loop LoRA (longer trained) 60 lines at 4 loops. On MuSiQue at layer 6, last-loop-only adds 6.3 points, every-loop 11.7 (4 loops).
10. HelixLoop, https://arxiv.org/abs/2612.24497 : static per-pass scaling "barely helps" (140M, from scratch; this scales blocks, not a LoRA). Per-pass core LoRA beats bare decoupling.
11. Jacobian lens, https://arxiv.org/abs/2609.01924 : Huginn can be edited only in the last window; Ouro in every loop, but edits in loop 2 are mostly undone later.

## Inkling-2-Mini
- Engines and trainers apply ONE adapter on all three passes: https://github.com/incoai/splash/pull/1234 , https://github.com/Wallawalla47/Infernix/blob/main/docs/lora.md , https://github.com/OpenPipe/ART/issues/1246 (plan). vLLM source was not read (guessed paths returned 404).
- Patronus AI, 2026-12-22, https://www.patronus.ai/blog/language-steering-weight-editing : the same steering vector at layer 17 switches the answer language in 0 / 25 / 99 percent of prompts for pass 1 / 2 / 3. Each pass restarts from the layer-5 output; only pass 3 feeds layers 18-23. Activation steering, not LoRA.
- satellitedown, https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine : own weight per pass. [M] I read the 1.8 MB safetensors file: attn_weight and mlp_weight have 48 entries, one per visit. For layer 6 (visits 6, 18, 30): attention 1.178 / 1.366 / 1.135, MLP 1.084 / 1.752 / 1.881. The directions are per visit too (48 x 2304). It subtracts a direction behind a detector; it is not a LoRA. The metadata gives a peak-and-distance shape over visits, found by search.
- OBLITERATUS, https://huggingface.co/OBLITERATUS/Inkling-2-Mini-OBLITERATED : strength 2.5 in the loop, 4.0 outside. One value for all passes. Self-reported.
- 1-loop draft adapter, https://huggingface.co/tarat122/inkling-selfspec-p1-draft : trained for a 1-loop run, not a per-pass strength inside a 3-loop run. (It is a drafter; noted only as prior art, not proposed.)
- weft-loom issue 40, https://github.com/Moissanite-Labs/weft-loom/issues/40 : lists shared versus per-pass LoRA on Inkling as an untested, unapproved idea.

## What it means for the engine [E]
- Shared strength can be merged into the weights. Different strength per pass cannot, because the three passes read one weight copy. It needs the runtime low-rank term, or up to three attention copies for the 12 core layers.
- Cost of storage is tiny at runtime: keep A and B once and multiply by g[pass]. That is one scalar per pass.
- If the adapter is off in layers 0-5 and passes 1 and 2, then 6 + 12 + 12 = 30 of 48 visits keep adapter-independent caches for the same token prefix. Switching adapters would only redo 18 visits (37.5 percent). This needs those 30 visits' caches plus the pass-2 outputs that pass 3 and its messages read. Whether quality survives is unknown.
- Risk: the harness adapters were trained with all passes on. Loop Dropout shows a normal LoRA can collapse when only one loop is on. So test mild vectors first (1,1,1 as control; 0.5,1,1; 1,1,0.5; 1,1,1.25), then 0,0,1.
- A loss-only test is not enough. Score real tool-call generation.

## Gaps
- No source measures per-pass strength on the pi/opencode/hermes/codex/omp/dsh adapters.
- Evidence for shared versus separate comes from Ouro, Huginn and Qwen retrofits, not a looped expert model with message gates.
- Code behind most papers was not run.
