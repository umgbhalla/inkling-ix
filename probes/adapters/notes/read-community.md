# Community adapters on Inkling-2-Mini that could join an OpenCode adapter

Read 2026-12-23. [M] = measured now on this Mac's CPU. [S] = the source says so. [E] = estimate. No card number was reproduced here. No combined model was run.

## Short answer

1. Best first partner: Swift (short thinking). Attention only, exact same 96 matrices as the OpenCode adapter, Apache-2.0, 26.8 MB as a LoRA, five-seed evals including agent tasks.
2. Best narrow partner: plan-then-stop Halo LoRA. Attention only (plus the small relative-position matrix), three training seeds, broad regression checks. But the fault does not appear in coding prompts, so gain in OpenCode may be zero.
3. Smallest edit: autotrust concise, six matrices after the loop.
4. Good evidence but needs expert support: Prime, compact-thinking. Attention-only cuts are different, untested models.
5. Do not stack: caveman-1, SamLegion SWE, eager-edit at full weight, Forge v1, Wordle, five-tools. Decision adapters are a separate mode, not a merge partner.
6. Nobody was found who published Swift, plan-then-stop or concise on top of the harness-hub OPENCODE adapter. The nearest is Unbound v3 + Fast + pi.

## Table

| Repo | Changes | Evidence | Licence | With OpenCode |
|---|---|---|---|---|
| ukisai/Swift-Inkling-2-Mini; LoRA cut by Cold-ServeLabs | q/k/v/o, r32 cut holds 87.0% of delta energy | 5 seeds; TB2.1 57.98 to 57.75, thinking tokens -25.2%; DeepSWE 28.32 to 36.58 (3 runs), -38.1% | Apache-2.0 | Plausible, first test |
| wthrajat/...plan-then-stop-Halo-LoRA | q/k/v/o + relative position, r32 a32 | 11.9% to 0.8%; BFCL -0.4 [-1.4,+0.6]; valid agent calls 98.5 to 99.4 | Apache-2.0 | Plausible, narrow gain |
| wthrajat/...plan-then-stop-LoRA (Tinker) | all-linear r32 a32: attention, gate, experts, lm_head | 35% to 1%; coding control 288/288 both | Apache-2.0 | Prefer the Halo one |
| autotrust/inkling-2-mini-concise | wo_ud in layers 18-23 only, one direction | LCB +2.3 [-2.9,+7.4]; thinking -6 to -15%; IFBench -2.0 | Apache-2.0 | Plausible, small gain |
| Lucebox Fast; theideaisthere Fast-Delta | wo_ud in 24 layers | stacked with pi in fritskarl build | card says Apache for the family; check Lucebox itself | Alternative to Swift, not extra |
| caveman-so/caveling-2-mini | 168 BF16 attention tensors, full merged model | TB2.1 avg@3, base 83.8 to 84.6 average, reasoning tokens -42.6% | Apache-2.0 | Plausible by delta; no LoRA found |
| nokeepai Prime LoRA v1.1 | attention + gate + experts, r32 a32 | 15 debugging tasks 80 to 100% (wide intervals); tokens 23,920 to 2,092 | Apache-2.0 | Needs expert LoRA |
| schneewolflabs compact-thinking | attention + gate + experts + lm_head, r32 a32, 4.18 GB | maths 96.4 to 97.0; code 94.4 to 92.4, median 14.0k to 4.4k | Apache-2.0 (data MIT) | Needs experts; 97.5% of weights there |
| mcbelotti eager-edit | q/k/v/o + relative position r16 | 53 tasks: 26.7 to 24.0 passed; tokens 28.5k to 12.5k | Apache-2.0 | Low weight only |
| cdayai Forge v1 | q/k/v/o r32 a64 | bad calls 8.19 to 0.44%; but abstention 85.3 to 57.4% | Apache-2.0 | Avoid |
| SamLegion888 SWE | attention r16 | 3 held-out rows, no task score | Apache-2.0 | Avoid |
| shoemoney five-tools | all-linear r32 | 108 vs 102 of 140 for its own five tools | Apache-2.0 | Off topic; useful recipe |
| austindixson ToolCall cartridge | turns off 13.2M gate weights in experts | ToolAlpaca 32 to 66 of 97 | Apache-2.0 | Made for 4-bit MLX, not our weights |
| tensorninja2 decision-2 | seven attention projections r16 a32 + pointer head | locked test 0.843 on 1,200 | Apache-2.0 | Separate mode; .ninfer file |
| bipul22 decision | attention + experts r16 a32, 1.6 GB | 85.0 to 92.5% public validation | Apache-2.0 | Separate mode |
| tensorninja2 caveman-1 | seven attention projections r16 a32 | "Do not use it for real work" | Apache-2.0 | No |
| jstarks WSP | output + loop_mlp_gain(17) or attn_output(23), r8 GGUF | 136 vs 133 of 155; on 3-bit | Apache-2.0 | Idea is portable; gain is noise level |
| rapid-mlx Adaptive-Harmonic | no LoRA; 4 MB bridge, 6 loops not 3 | +42/0 on 1,675, mostly a retry on cut-off answers | Apache-2.0 | Orthogonal, but costly |
| soumyarupsarkar Penance | six attention projections r32 a64 | AgentDojo attacks 50 to 0 of 1,898; benign use 89.7 to 87.6 | Apache-2.0 | Plausible for safety |

URLs: https://huggingface.co/ + repo name. All were opened, except the Lucebox model card, which was read only through the Fast-Delta card.

## Measurements [M]

Scripts: read-community-cosines.py, read-community-rounding.py. Output: read-community-cosines.txt. Downloaded weights: read-community-files/.

- OpenCode delta is 0.194% of base q/k/v/o norm. Swift cut 0.403%. plan-then-stop Halo 0.160%. Prime (attention part) 0.181%. Compact (attention part) 0.303%. Eager-edit 0.671%. Forge 0.491%. Penance 0.524%. Atomic Hermes 0.601% at full scale. One-pass 0.814%.
- Cosine of OpenCode with every community adapter checked: |cos| at most 0.003 (concise 0.005). The six harness-hub adapters among themselves: 0.024 to 0.056.
- Near-zero cosine is expected for unrelated low-rank updates in a big space. It shows no direct cancelling. It does NOT show the behaviours add up.
- About half of OpenCode's delta energy (0.51) sits in layers 6-17, which run three times.
- Rounding: base + OpenCode delta rounded once to BF16 leaves an error of 0.60 times the delta norm; 39% of entries change; 0.82 of the delta survives along its own direction. Swift 0.34 / 0.97. plan-then-stop 0.67 / 0.73. (8 of 24 layers, nearest rounding.) So: sum all deltas first, then round once, or keep the merged attention in 32-bit, or run the LoRA live. Do not merge one after another.
- Caution: Caveling's difference from base looks high-rank (top 32 directions hold 35-60% in layers 5, 12, 23). Part of that is probably BF16 rounding. A small LoRA cut of it would lose much.

## Published stacking evidence [S]

- harness-hub: pi + hermes + opencode at weights 1/3, 1/2, 1 on Terminal-Bench 2.1: average 49.2, 52.5, 50.0%, base 43.3. OpenCode alone: 47.1, 55.2, 47.1, base 44.8. Full sum over-applies. https://huggingface.co/blog/harness-adapters-at-scale
- fritskarl: Unbound v3 (has Prime) + Fast + pi LoRA: 8 runs of one project, no loops, 38 calls, 3.9 min; without Fast 51 calls, 5.1 min. An older stack with an anti-overthinking part looped on 286 identical calls. Very small test. https://huggingface.co/fritskarl/Inkling-2-Mini-Unbound-v3-Fast-pi-oQ4e
- AtomicChat Hermes LoRA: scale 1.0 solved 0/4 calibration tasks, 0.25 and 0.5 solved 2/4. https://huggingface.co/AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA

## Suggested tests

Weights are a starting grid, not known optima.
A. OpenCode 1.0 (control). B. OpenCode 1.0 + Swift 0.5. C. OpenCode 0.5 + Swift 0.5. D. best of B/C + plan-then-stop 0.5. E. OpenCode 1.0 + concise.
Judge: tasks passed, output tokens, longest repeated identical call, turns ending with no call. Adapters were trained at different efforts (Swift at max; harness-hub blog adapters served with thinking off), so test effort none and high apart.
Live LoRA cost [E]: q/k/v/o hold 18.87M weights per layer; one r32 adapter adds 0.56M, 3.0% more attention matrix weights; two add 5.9%. Merged costs nothing extra.

## Loader warnings

- plan-then-stop author: vLLM accepted the LoRA on Inkling attention and left outputs unchanged. Check that logits move. https://huggingface.co/wthrajat/Inkling-2-Mini-plan-then-stop-Halo
- Three name styles: wq_du/wk_dv/wv_dv/wo_ud; q_proj.linear...; stacked expert tensors from Tinker.
- eager-edit peft/ is alpha 32, vllm/ is alpha 16 with scale already folded in; both give the same delta [M]. Read alpha from the config next to the file.

## Gaps

- No independent repeat of any card's numbers was found or done.
- No test of an adapter mix on our weights or in OpenCode.
- Expert deltas were not compared.
- Caveling: only 3 of 24 layers sampled.
- Search covered Hugging Face listing (1,583 repos seen by name) and cards; no wide web or forum search.
