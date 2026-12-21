```text
id:         R-DAT-02
level:      L4
module:     ix-bench
status:     partial
owner:      research-subagent
depends:    GAP-DAT-01 (FineWeb/code slices)
produces:   probes/results/DAT-02.md (eval selection + licences + harness notes + pinning plan)
acceptance: Eval list with dataset/config/split/licence/harness verified; proposals marked; baseline numbers [M] pending M2/M4 run
branch:     pk/R-DAT-02
```

# Findings (tags: [S] source fetched 2026-12-21 [M] checked/derived [E] proposal/estimate [unverified])

- Proposed primary FAST-gate suite (Base, plain-completion/few-shot; pin in `interp/evals/`):
  - HellaSwag (`Rowan/hellaswag`, val 10,042; MIT per HF README; lm-eval `hellaswag` acc/acc_norm; 10-shot proposal [E]).
  - ARC-Easy (`allenai/ai2_arc` ARC-Easy test 2,376; CC-BY-SA-4.0; lm-eval `arc_easy` acc/acc_norm; 25-shot proposal).
  - ARC-Challenge (test 1,172; CC-BY-SA-4.0; lm-eval `arc_challenge`; 25-shot proposal).
  - PIQA (`ybisk/piqa`/lm-eval `baber/piqa`, val 1,838; **licence unknown** — flag; acc/acc_norm; 5-shot proposal).
  - LAMBADA OpenAI (`EleutherAI/lambada_openai` test 5,153; MIT; `lambada_openai` loglikelihood acc/perplexity; 0-shot per YAML).
  - GSM8K (`openai/gsm8k` main test 1,319; MIT; `gsm8k` generate_until exact_match strict+flexible, greedy temp 0; YAML `num_fewshot: 5` [S]).
  - Held-out FineWeb-Edu PPL (ODC-By; fixed 1M-token slice pinned under GAP-DAT-01; bits/byte) [proposal].
  - Code PPL on pinned held-out MBPP sanitized/HumanEval solutions (MBPP CC-BY-4.0, HumanEval MIT; token NLL not pass@1) [proposal].
- Optional/secondary: WinoGrande (Apache-2.0 upstream; val 1,267; `winogrande` acc; 5-shot proposal), OpenBookQA (Apache-2.0 upstream; test 500; `openbookqa` acc/acc_norm; 5-shot proposal), CommonsenseQA (MIT; val 1,221; `commonsense_qa` acc; 5-shot proposal), MMLU (MIT; test 14,042; 5-shot dev; `mmlu` group), HumanEval/MBPP pass@1 diagnostic only (not Base gate) [S dataset facts; proposals marked].
- Licensing verified via HF API + upstream repos; HellaSwag MIT from HF README line; ARC CC-BY-SA-4.0 (share-alike); HF cards for WinoGrande/OpenBookQA say no tag/unknown but upstream GitHub licenses are Apache-2.0; PIQA licence unknown (risk) — do not redistribute; local eval use only; alternative clean replacement CommonsenseQA/WinoGrande if policy forbids.
- Harness: lm-eval-harness main task YAML paths verified (`hellaswag`, `arc/arc_easy`, `arc_challenge`, `piqa`, `lambada_openai`, `gsm8k`, `winogrande/default`, `openbookqa`, `commonsense_qa/default`, `mmlu/default/_default_template_yaml`, `humaneval`, `mbpp`); pin harness commit, YAML hash, dataset revision SHA, shots, prompt rendering, and replicate lm-eval exactly for our engine harness; base model no chat template, no system prompt; BOS/tokenizer parity needed first (GAP-MOD-04).
- Gate rule: paired per-item C-mode vs FAST; require ≤1.0 point absolute delta per primary task (plan §7.5) with paired bootstrap CI; report raw acc + acc_norm; absolute scores are context only (contamination/public tasks; Base may be weak on GSM8K/code).
- Baseline numbers [M]: **not measured** (requires Python X reference / engine; no model here). Status partial pending M2/M4 run. Do not reuse Instruct model card or SGLang varloop numbers.
- Full tables, splits, licences, YAML paths, commands in `probes/results/DAT-02.md`.
