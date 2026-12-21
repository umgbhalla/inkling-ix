# GAP-DAT-02 — Few-shot capability evals for Base to gate FAST modes

Status: partial — eval selection + licence/harness verification complete; baseline numbers [M] not yet run (pending M2 reference / M4 engine; no model weights or reference in this repo)
Date: 2026-12-21
Tags: [S] source opened/fetched today; [M] checked locally/by script; [E] proposal/estimate; [unverified] not checked.

Design principle: `Inkling-2-Mini-Base` is a pretrained base model with no chat template (`tokenizer_config.json` has no `chat_template`; eos 199999, generation defaults temp 1.0, do_sample true) [M: HF Base files]. Therefore use **plain-completion / log-likelihood few-shot scoring**, not chat/instruction prompts. Absolute scores are only context (and may be contaminated/weak for a base model); the **gate is paired**: for each pinned task, FAST must be within 1.0 point absolute of C-mode (plan §7.5), with enough items that a 1-point shift is resolvable by paired bootstrap.

## 1. Proposed pinned suite (primary gate: L5 core)

Use these 7 core metrics to gate FAST modes (in addition to KL/top-1/PPL on the GAP-DAT-01 corpus). Dataset existence, split sizes, and licence lines verified [S] on 2026-12-21 via HF API / dataset README / lm-eval YAML; few-shot counts not fixed by lm-eval YAML are marked **proposal [E]**, to be pinned in `interp/evals/`.

| # | Task / dataset config | Split / items [S] | Licence [S] | Metric / harness | Few-shot & template | Status |
|---|---|---|---|---|---|---|
| 1 | **HellaSwag** (`Rowan/hellaswag`) | validation 10,042 (test 10,003; train 39,905) | MIT (HF dataset README "MIT" link to rowanz/hellaswag LICENSE) | `acc`, `acc_norm` (lm-eval task `hellaswag`, `open_type` multiple_choice; doc_to_text `{{query}}`, choices) | Proposal 10-shot (standard) [E]; pin template from lm-eval utils.process_docs | Dataset/licence/harness verified; shots proposal; baseline pending |
| 2 | **ARC-Easy** (`allenai/ai2_arc`, config ARC-Easy) | test 2,376 (validation 570; train 2,251) | CC-BY-SA-4.0 (HF API) | `acc`, `acc_norm` (lm-eval `arc_easy`; "Question: …\nAnswer:", choices text; decontamination query) | Proposal 25-shot [E]; pin from lm-eval | Verified dataset/licence/harness; baseline pending |
| 3 | **ARC-Challenge** (`allenai/ai2_arc`, config ARC-Challenge) | test 1,172 (validation 299; train 1,119) | CC-BY-SA-4.0 | `acc`, `acc_norm` (lm-eval `arc_challenge`, includes arc_easy.yaml) | Proposal 25-shot [E] | Verified; baseline pending |
| 4 | **PIQA** (`ybisk/piqa`; lm-eval yaml uses `baber/piqa`) | validation 1,838 (train 16,113; test 3,084) | **Unknown** on HF (`ybisk/piqa` card `license: unknown`; `baber/piqa` has no licence tag) — flag for redistribution; local research use ok, do not ship dataset | `acc`, `acc_norm` (lm-eval `piqa`; "Question: {{goal}}\nAnswer:", choices [sol1,sol2]) | Proposal 5-shot [E] | Verified harness; **licence unknown**; baseline pending |
| 5 | **LAMBADA (OpenAI)** (`EleutherAI/lambada_openai`) | test 5,153 | MIT (HF API) | `acc` + `perplexity` (lm-eval `lambada_openai`, output_type loglikelihood; last-word target) | 0-shot (YAML no fewshot train split) [S] | Verified; baseline pending |
| 6 | **GSM8K** (`openai/gsm8k`, config main) | test 1,319 (train 7,473) | MIT (HF API) | `exact_match` (lm-eval `gsm8k`: strict-match regex `#### (number)` and flexible-extract; generate until `Question:`, `</s>`, `<|im_end|>`; greedy do_sample false, temp 0) | **5-shot** train (YAML `num_fewshot: 5`), plain "Question: …\nAnswer:" continuation [S] | Verified config/licence/harness; base model expected weak but relative gate valid; baseline pending |
| 7 | **Held-out FineWeb-Edu PPL** (`HuggingFaceFW/fineweb-edu` or FineWeb; pin shard+hash under GAP-DAT-01) | fixed 1M-token slice (e.g. 1 shard subset) — pin in GAP-DAT-01 | ODC-By (HF API) | Token-level NLL/perplexity (bits/byte) via engine/scoring, not lm-eval generation; same corpus/prompt set as GAP-DAT-01 | 0-shot continuation | Proposal; dataset licence verified; slice/baseline pending GAP-DAT-01 |
| 8 | **Code PPL** (pinned held-out code corpus: e.g. MBPP sanitized/HumanEval canonical solutions) | fixed ≤100k tokens; MBPP (`google-research-datasets/mbpp`, config sanitized/test or full; 257–500 test) / HumanEval test 164 | MBPP CC-BY-4.0; HumanEval MIT (HF API) | Token-level NLL (code PPL), not pass@1 (base model cannot follow instruction) | 0-shot; build concatenated solutions with separator, hash pinned | Proposal; use only as relative FAST gate; pass@1 optional diagnostic later |

Rationale for core: matches `spec/07-bench.md` and PLAN_FINAL §5.4 L5 (HellaSwag, ARC-e/c, LAMBADA, PIQA, few-shot GSM8K, code PPL) plus held-out FineWeb PPL; covers commonsense reasoning, science QA, reading/language modeling, arithmetic reasoning, and code distribution. All are log-likelihood or greedy-decode metrics, no sampling randomness except GSM8K greedy deterministic. Base prompting uses plain text completion.

## 2. Optional / secondary tier (use if cheap or for extended reports)

| Task | Dataset | Split/items [S] | Licence [S] | Harness/metric | Few-shot proposal [E] |
|---|---|---|---|---|---|
| WinoGrande | `allenai/winogrande` config `winogrande_debiased` (lm-eval `winogrande` uses `winogrande_xl`) | validation 1,267 (test 1,767) | Apache-2.0 upstream GitHub `allenai/winogrande` (HF card has no licence tag) | lm-eval `winogrande` multiple_choice `acc` | 5-shot |
| OpenBookQA | `allenai/openbookqa` config main | test 500 (validation 500; train 4,957) | Apache-2.0 upstream `allenai/openbookqa` LICENSE (HF card says unknown) | lm-eval `openbookqa` `acc`, `acc_norm` | 5-shot |
| CommonsenseQA | `tau/commonsense_qa` | validation 1,221 (test 1,140; train 9,741) | MIT (HF API) | lm-eval `commonsense_qa` multiple_choice `acc` | 5-shot |
| MMLU | `cais/mmlu` config all | test 14,042 (dev 1,531; validation 1,531) | MIT (HF API) | lm-eval `mmlu` group (per-subject multiple_choice `acc`, weighted aggregate; template `_default_template_yaml`: question + A–D + Answer:, choices A–D; `fewshot_split: dev`) | 5-shot from dev (lm-eval standard; confirm pinned config) |
| HumanEval / MBPP pass@1 | `openai/openai_humaneval` (test 164), `google-research-datasets/mbpp` full test 500 | — | MIT / CC-BY-4.0 | lm-eval `humaneval` (num_fewshot 0, pass@1), `mbpp` (num_fewshot 3, pass@1) | **Not a Base gate**; diagnostic only; use code PPL instead |

## 3. Licence notes

- Verified licences [S]:
  - MIT: `Rowan/hellaswag` (HF README), `EleutherAI/lambada_openai`, `openai/gsm8k`, `cais/mmlu`, `tau/commonsense_qa`, `openai/openai_humaneval`.
  - Apache-2.0: `allenai/winogrande` and `allenai/openbookqa` (upstream GitHub repo licence; note their HF dataset cards have no licence tag / say unknown).
  - CC-BY-SA-4.0: `allenai/ai2_arc` (share-alike; attribution/SA applies if results redistribute dataset text; internal eval fine).
  - ODC-By: `HuggingFaceFW/fineweb`, `HuggingFaceFW/fineweb-edu` (attribution; internal fine).
  - CC-BY-4.0: `google-research-datasets/mbpp`.
  - **Unknown**: `ybisk/piqa` (HF card license: unknown) / `baber/piqa` (no licence tag) — do not redistribute; flag to coordinator as a licence risk. Alternative clean replacement if policy forbids unknown: CommonsenseQA (MIT) or WinoGrande (Apache-2.0). Note PIQA is cited in plan/spec L5; keep as primary but record risk ([GAP-DAT-03] follow-up).
- Apache-2.0 model Base; no dataset derivatives will be redistributed in repo; eval harness only caches hashes/pinned IDs (plan disk ledger). HellaSwag original GitHub access via API returned blocked earlier (GitHub API repo lookup blocked) but HF README states MIT; confirm upstream licence before redistribution [S HF README, upstream repo API blocked -> minor risk].

## 4. Harness and pinning notes

- Verified lm-eval-harness main task YAML paths (fetched 2026-12-21 from `EleutherAI/lm-evaluation-harness`):
  - `lm_eval/tasks/hellaswag/hellaswag.yaml` (multiple_choice, acc/acc_norm)
  - `lm_eval/tasks/arc/arc_easy.yaml`, `arc_challenge.yaml` (multiple_choice, acc/acc_norm, decontamination)
  - `lm_eval/tasks/piqa/piqa.yaml` (multiple_choice, acc/acc_norm, decontamination)
  - `lm_eval/tasks/lambada/lambada_openai.yaml` (loglikelihood, acc/perplexity)
  - `lm_eval/tasks/gsm8k/gsm8k.yaml` (generate_until, 5-shot, exact_match with strict/flexible extract)
  - `lm_eval/tasks/winogrande/default.yaml`, `openbookqa/openbookqa.yaml`, `commonsense_qa/default.yaml`, `mmlu/default/_default_template_yaml`
  - `lm_eval/tasks/humaneval/humaneval.yaml`, `lm_eval/tasks/mbpp/mbpp.yaml` (diagnostic)
- Pin: repo commit SHA of lm-eval-harness, dataset revision SHA (HF API), task YAML content hash, `num_fewshot`, replication, and prompt/template rendered form in `interp/evals/`. Since we implement our own engine harness, each task's `doc_to_text`, `doc_to_choice`, `doc_to_target`, filter, and metric must be transcribed exactly and tested by running both our harness and lm-eval on a small HF reference model/checkpoint (or on C-mode vs Python X) to confirm identical item-level loglikelihoods/choice scores; document any deviations.
- Base-model specifics:
  - No chat template; use plain continuation strings exactly as above (e.g. "Question: …\nAnswer:", HellaSwag query/choices). Do not prepend system/chat tokens.
  - BOS behaviour is open (GAP-MOD-04); pin tokenization (HF tokenizers vs tiktoken parity) before numbers; use same tokenizer for all modes.
  - Proper scoring: score each choice by sum log p(choice tokens | context + prior choices), length-normalized (`acc_norm` = normalize by byte/char length in HellaSwag/ARC/PIQA as lm-eval does) and report unnormalized `acc` too. For LAMBADA loglikelihood of last word, acc + perplexity. For GSM8K greedy max_new_tokens pinned (e.g. 256/512), exact_match strict and flexible; base model may emit few correct answers but paired C-vs-FAST deltas gate.
  - For FAST gate: require |FAST − C| ≤ 1.0 percentage point on each core task (plan §7.5); compute paired per-item correctness differences + bootstrap CI; also report raw scores. Use full official splits for gate, or pre-commit a fixed stratified subset if runtime forces; mark any subset. Estimate [E]: loglikelihood tasks are cheap on GPU but GSM8K generation of 1,319×~256 tokens is the main cost; run baseline in M2 on Python X if feasible (may take hours on CPU) and on engine M4; measure actual [M] costs before finalizing budgets.
  - Contamination: absolute numbers are not capability claims; tasks are public and likely in training data. Use only relative paired FAST gate + sanity floor; do not tune on test sets; dev/validation choices fixed.
  - Base model supports 512K context [S HF Base card/config], but these tasks are short; no long-context eval here (address separately with GAP-DAT-01/long tasks).

## 5. Verified vs proposal vs open

| Item | Status |
|---|---|
| Dataset files/splits/licences (table) | Verified [S] via HF API/dataset cards 2026-12-21 |
| lm-eval task configs/prompt formats | Verified [S] YAML fetched from main; pin commit SHA before use [open to pin] |
| Core + secondary task selection | Proposal [E], based on spec/07 + PLAN_FINAL §5.4 L5 |
| Few-shot counts (10/25/5/0/5) | Proposal [E] except GSM8K 5-shot (YAML [S]); pin after first run |
| PIQA licence | **Unknown**; flagged [S] |
| Baseline numbers [M] | **Not yet run** — no model/reference in this repo; must run on Python X / reference and engine in M2/M4; do not copy Instruct model-card or SGLang varloop numbers (different model/mode) |
| Code PPL corpus and FineWeb slice | Pending GAP-DAT-01 / pinning in interp/evals |

Done criterion remains: pinned eval list + baseline numbers [M] in M2 (reference) and M4 (engine), then FAST gate uses the same pinned suite.

## 6. Commands used

```bash
# HF dataset licence/split metadata
python3 - <<'PY'  # urllib GET https://huggingface.co/api/datasets/<id> & datasets-server.huggingface.co/info?dataset=<id>
...
PY
# lm-eval task YAMLs
curl -s -L https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/lm_eval/tasks/<path>.yaml
# upstream licence checks
curl -s https://api.github.com/repos/allenai/winogrande
curl -s https://api.github.com/repos/allenai/openbookqa
curl -s https://api.github.com/repos/ybisk/piqa
```
