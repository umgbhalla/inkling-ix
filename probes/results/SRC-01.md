# GAP-SRC-01 — Inkling 2 Mini benchmark numbers (context only)

Status: closed
Date: 2026-12-21
Scope note: all numbers below are for the released **Instruct** model `thinkingmachines/Inkling-2-Mini`, not `Inkling-2-Mini-Base`. This gap is context only (P3); no decision uses these numbers. Tags: [S] source opened/fetched 2026-12-21; [M] locally computed/checked; [E] inference/estimate; [unverified] snippet only.

## Sources fetched

| Id | URL | Fetched content |
|---|---|---|
| MC | https://thinkingmachines.ai/model-card/inkling-2-mini/ | full model card HTML 233,809 bytes [M]; §1–5 incl. evaluation table |
| AA-M | https://artificialanalysis.ai/models/inkling-2-mini | live model page HTML 973,093 bytes [M]; Intelligence Index v5.1 summary |
| AA-P | https://artificialanalysis.ai/providers/thinking-machines | provider comparison table (search snapshot + page) |
| AA-A | https://artificialanalysis.ai/articles/inkling-2-mini | release-day article, 2026-11-20 [S] |
| AA-C | https://artificialanalysis.ai/models/comparisons/inkling-2-mini-vs-qwen3-8-flash-next | comparison table [S] |
| MS-1 | https://www.mindstudio.ai/blog/inkling-2-mini-benchmarks | Nov 21, 2026 blog HTML 107,226 bytes [M] |
| MS-1b | https://www.mindstudio.ai/blog/inkling-2-mini-benchmark-scores | Nov 21, 2026 second blog [S] |
| MS-2 | https://www.mindstudio.ai/blog/inkling-2-mini-local-coding-model | Nov 24, 2026 blog HTML 108,125 bytes [M] |
| LS | https://llm-stats.com/models/inkling-2-mini | page HTML 302,190 bytes [M]; page has human-verification gate; extracted HTML-text + search snapshot [S] |
| DP | https://dataphoenix.info/news/artificial-analysis-inkling-2-mini-benchmark | Nov 21, 2026 news explaining AA release methodology [S search result] |
| BA | https://www.benchmarkalmanac.com/models/inkling-2-mini/ | 2026-12-19 snapshot [S search result] |
| TT | https://trustthebench.com/models/thinking-machines-inkling-2-mini | 2026-12-19 snapshot [S search result] |
| HF-B | https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base | Base model card (released 2026-12-11; context 512K) [S] |

## Conflict table and resolution

| Item | Values seen | Source / date | Resolution |
|---|---|---|---|
| AA Intelligence Index | **20.1** (AA Index v5.0) | MC table, MS-1, MS-1b, BA "lab says"; article AA-A says "20" on release day (profile v5.0.1) | Vendor-copied AA v5.0 figure [S]. |
| | **20** (release article) | AA-A (2026-11-20), DP (v5.0.1) | Release-day snapshot; AA later updated index to v5.1. |
| | **19** (live, v5.1) | AA-M live model page: "#3 / 6, 19 Artificial Analysis Intelligence Index", v5.1 (9 evals) | Current live independent score after index version change; not a contradiction, a version drift [S]. |
| | 20.0 | BA "AA Intelligence Index v5" leaderboard [S] | Rounded/legacy version snapshot. |
| | 20.1 tied with Qwen3.8-27B | MC table row; MS-1 says ties Qwen3.8-27B; MS-2 says "tying it with Qwen3-235B" | MS-2's comparison name differs (likely a different/model-name error); trust MC and AA-A. |
| Active params | **5.4B active** per token (total 26.4B) | MC, AA-M, AA-A; AA-A adds "3.1B unique weights per text token" | Correct headline per token incl. looping; MC note: 3.4B single pass, each extra pass ~+1.0B → 5.4B at 3 passes [S]. |
| | **3.4B active** (with 5.4B effective) | MS-1, MS-1b, LS, TT | Not a contradiction: 3.4B per single forward pass / unique active weights; 5.4B effective with 3 passes [S MC note]. |
| Context window | **1M** | MC (Instruct), AA-M, LS | Correct for Instruct [S]. |
| | **262k** | AA-P provider table row for Inkling 2 Mini [S snapshot] | Conflict: likely provider/endpoint limit or stale provider entry (AA also lists DeepInfra + Thinking Machines providers); unresolved [S]. |
| | **512K** for Base | HF-B model card + Base config `model_max_length: 524288` [M] | Base differs; do not confuse with Instruct 1M. |
| Output speed | **98 tok/s** | AA-M live summary ("Time to first answer token 52.45s; Output speed 98 tok/s") | AA-M live. |
| | **102 tok/s** | AA-C comparison table / AI Stats snapshot [S] | Same AA family page, different refresh; minor drift. |
| | **280 tok/s** | MS-2 (Nov 24) "generated at 280 tokens per second" | Likely different host/provider/endpoint or launch-day measurement; conflicts 2.7–2.9× with AA. Mark conflict [S]; do not use for perf targets. |
| Time per AA index task | 37.6 min | AA-M live | Current v5.1 |
| | 35.0 min | AA-P provider table | Current provider page (drift) |
| | 36.1 min / 45.7 min | AA-C / TrustTheBench 2026-12-19 | Snapshots differ; 45.7 likely different aggregation; conflict unresolved [S]. |
| | 9.0 min | AA-A release article; DP says 9 min; MS-2 says "just under 10 minutes" | Release-day AA used Tinker list prices + measured output rate over full request; superseded by current 35–38 min [S AA-A, DP]. |
| Cost per index task | **$0.59** | AA-A release; MS-2 "59 cents"; DP "estimated $0.59" | Release-day estimate using Tinker prices ($0.15/$0.50/$0.015) and measured output speed [S DP]. |
| | **$0.71** | AA-M live; AA-P; AA-C; TT | Current live value; conflict resolved as time/version drift. |
| Output tokens per task | 221k | AA-M live (very verbose; input 33.3M tokens/task; output/input 0.664%) | Current v5.1 |
| | ~152k | AA-A release article | Release snapshot; version drift [S]. |
| First-answer latency | 52.45 s | AA-M | live |
| | 53.14 s (TTFT 3.22 s) | AA-C | comparison snapshot |
| | 51.37 s | AA-P | provider snapshot |
| | 75 s | TT 2026-12-19 snapshot | different snapshot/site; conflict unresolved [S]. |
| Cached input price | $0.015/M | MC, AA-A, LS text, DP | Canonical Tinker price [S]. |
| | $0.01/M cached input, blended $0.17/M | LS header card on same page ("$0.15 in · $0.01 cached input · $0.50 out") | Internal LS inconsistency vs its own summary text ($0.015) and MC; likely presentation rounding/error; use $0.015 [S]. |
| Pricing input/output | $0.15 / $0.50 per 1M | MC/Tinker, AA, LS, MS | Consistent. |
| "Best" claims | MS-1/1b: "SWE-Bench Verified 79.2% (best)", "SWEBench Multilingual 73.7% (best)" | MS-1 | **Misread**: MC table marks both as "(Second-best reported score in this row)" — Beam 1.0 is 80.1% (SWEBench Verified) and 78.0% (SWEBench Multilingual) [S MC]. Also MS-1 says "Terminal Bench v2.1 71.6% (second)" correct (Qwen3.8-27B 73.0%). |
| | FrontierCode v2.0 15.1% best; DeepSWE 48.2% best; Terminal Bench v4.0 5.6% tied best; SWEBench Pro v2 Hard 77.9% best | MS-1/MS-1b | Confirmed as marked in MC table (ties/best reported in that row) [S MC]. |
| AA index comparison name | Qwen3.8-27B 20.1 tie | MC, MS-1, AA-A | AA-A compares Qwen3.8 27B (xhigh) and Nanbeige4.3-33B; MS-2 "Qwen3-235B" is a different claim, probably error. |

## Canonical cited table (use only as context)

Model card (Thinking Machines, Nov 20 2026) — selected public benchmarks for **Inkling 2 Mini** [S MC]; values are vendor-reported, some marked "Best reported" within the card's comparator row. Where marked, include rank in row:

| Benchmark (harness) | Inkling 2 Mini | Row note in MC |
|---|---|---|
| AA Index (v5.0) | 20.1 | Best reported (tie with Qwen3.8-27B 20.1) |
| Vals Index (v2.2) | 46.5% | Best reported |
| FrontierCode v2.0 (stirrup v0.2.1) | 15.1% | Best reported |
| DeepSWE v1.1 (mini-swe-agent v2.4.6) | 48.2% | Best reported |
| Terminal Bench v4.0 (mini-swe-agent v2.4.6) | 5.6% | Best reported (tie with Qwen3.8-27B 5.6%) |
| Terminal Bench v2.1 (pi v0.83.0) | 71.6% | Second-best (Qwen 73.0%; Beam 80.1%) |
| SWEBench Pro v2 Hard (mini-swe-agent v2.4.6) | 77.9% | Best reported |
| SWEBench Multilingual (bash only) | 73.7% | Second-best (Beam 78.0%) |
| SWEBench Verified (bash only) | 79.2% | Second-best (Beam 80.1%) |
| SWEBench Multimodal v2 (mini-swe-agent vals) | 37.9% | Best reported |
| BrowseComp (with compaction) | 79.0% | Best reported |
| DeepSearchQA (with compaction) | 85.3% | Best reported |
| MCP Atlas Public | 82.7% | Second-best (Beam 83.2%) |
| AA-Briefcase v1.1 | 1263 | Second-best (Qwen 1391) |
| GDPVal-AA v2.1 | 1319 | Second-best (Qwen 1427) |
| JobBench | 49.6% | Best reported |
| AutomationBench-AA v1.0.6 | 41.8% | not best (Qwen 48.2%, Beam 48.5%) |
| EnterpriseOps-Gym | 42.0% | Second-best (Qwen 44.2%) |
| AA-AnalystAgent | 46.3% | Best reported |
| GPQA Diamond | 86.6% | not best (Qwen 90.5%, Beam 90.5%) |
| HLE-Diamond | 15.2% | Second-best (Qwen 15.3%) |
| HLE (text only) | 30.7% | not best (Beam 36.2%) |
| CritPt v2 Full / Hard | 31.4 / 17.0% | Second-best |
| ARC-AGI-1 | 84.5% | Second-best (Qwen 87.5%) |
| ARC-AGI-2 | 49.3% | Best reported |
| Apex 2025 | 34.4% | Best reported |
| ProofBench v1.1 | 18.0% | Best reported (tie Beam 18.0%) |
| AA-LCR v1.1 | 80.0% | not best (Muse 83.3%, Qwen 82.0%) |
| LongBench v2 | 66.9% | Best reported (tie Beam 66.9%) |
| GraphWalks BFS 256K | 69.7% | Best reported |
| MRCR v2 8-needle 256K–512K | 46.4% | Best reported |
| AA-Omniscience v1.1 score | −8.6 | not best (Beam 2.3%) |
| AA-Omniscience v1.1 non-hallucination | 63.4% | not best (Qwen 71.4%, Nemotron 69.5%) |
| MMMU Pro (Standard 10) | 74.9% | Second-best (Qwen 76.3%) |
| OmniDocBench v1.6 | 92.8% | Best reported |
| ScreenSpot Pro original/with Python | 76.5 / 87.7% | Best reported |
| HellaSwag/MMLU/GSM8K etc standard academic base tasks | not in model card table | Not reported by vendor; do not assume values. |

Artificial Analysis live page (v5.1) — independent [S AA-M], selected:
- Intelligence Index 19 (#3/6 in class; median 17); output speed 98 tok/s; time per index task 37.6 min; cost $0.71/task; input $0.15/M, output $0.50/M, cache discount 90%; TTFT 52.45 s; 221k output tokens/task; input 33.3M tokens/task; context 1M; total 26B; active 5.4B; Apache 2.0; text+image in, text out; reasoning yes.
- Evaluated benchmarks (9-eval v5.1 index composition: AA-Briefcase v1.1, AutomationBench-AA v1.5, Terminal-Bench 4.1, FrontierCode-AA 2.0, AA-Omniscience v1.1, GDP.pdf v1.1, HLE-Diamond, FrontierPhysics, Terminal-Bench-Science 0.1): AA-AnalystAgent 46.3%, AA-Briefcase v1.1 1263 Elo, AA-Omniscience v1.1 accuracy 20.53%, non-hallucination 63.38%, AA-PersonalityBench (Conviction 7, Expressiveness 14, Imagination 13, Informativeness 3, Organization 3, Slop 53, Transparency 23, Warmth 8), AutomationBench-AA v1.5 38.3%, Code2Video-AA 870 Elo, CritPt v2 Hard 17.0%, EnterpriseOps-Gym-AA 42.0%, FrontierCode-AA 2.0 15.1%, FrontierPhysics 0.0%, GDP.pdf v1.1 31.8%, GDPval-AA v2.1 1319 Elo, HLE-Diamond 15.2%, Terminal-Bench 4.0 5.6%, Terminal-Bench 4.1 5.6%, Terminal-Bench-Science 0.1 1.4%.
- Note AA v5.1 eval list differs from MC's v5.0 "AA Index"; never compare across versions.

Artificial Analysis release article (2026-11-20) [S AA-A]:
- 26B total / 5.4B active incl. 3 passes; 3.1B unique weights per text token; 1M context; Apache-2.0; matches Qwen3.8 27B (xhigh) and Nanbeige4.3-33B on index "20"; Pareto frontier intelligence vs size; ~152K output tokens per index task; ~38% more output tokens than Qwen3.8 27B for same score; ~2.8× less compute; $0.59 and 9.0 min per index task vs Qwen3.8 27B $3.53 / 38.2 min. DP notes per-evaluation reasoning settings not given and no matched-hardware test [S DP].

MindStudio blogs (Nov 21, Nov 24) [S MS-1/MS-1b/MS-2]:
- Repeat MC coding table and AA 20.1; introduce 3.4B/5.4B divide; MS-1 mislabels two second-best rows as best (above); MS-2 claims 280 tok/s, ~10 min, 59 cents and "Qwen3-235B" tie, conflicting with AA live 98 tok/s / 37.6 min / $0.71 and with MC comparator Qwen3.8-27B; also MS-2 mentions a hands-on agentic coding test where Inkling looped >1 hour without root cause and was stopped (anecdotal, not a benchmark) [S MS-2].
- MS-1b notes harness caveats (mini-swe-agent, bash-only) — reproduce from MC table if cited.

llm-stats (fetched 2026-12-21) [S LS]:
- Header text: "1M-token context window, pricing from $0.150/M input, $0.015/M cached input, $0.500/M output"; description "26.4B total / 3.4B active parameters; middle 12 of 24 layers run three times"; Apache 2.0; released 2026-11-20.
- Header card also shows "$0.17 / 1M · 20:1 in:out · $0.15 in · $0.01 cached input · $0.50 out" — conflicts with its own $0.015 cached input; unresolved page inconsistency; trust $0.015 [S].
- Benchmark rows are explicitly "sourced from the model's scorecard, paper, or official blog posts"; marked '*' = self-reported by model provider; examples: GDPval-AA 2.1 1319.0/3000, AA-Briefcase v1.1 1263.0/3000, OmniDocBench 0.93/1 (i.e. 92.8%), DeepSearchQA 0.85/1 (i.e. 85.3%), sourced "huggingface.co" (model card). No independent ranking data available on page [S].
- Therefore LS adds no independent benchmark values; it reformats vendor card numbers and carries an internal price conflict.

## Resolution

- Treat **Thinking Machines model card** (vendor-reported, AA v5.0) and **Artificial Analysis live page** (independent, v5.1) as two separate datasets keyed by version + date; never mix them.
- Conflicts are explained mostly by (a) AA index version v5.0/5.0.1 → v5.1 (20.1/20 → 19), (b) release-day cost/time estimates using Tinker prices and faster measured output speed vs later live hosting metrics ($0.59/9 min → $0.71/~36–38 min), (c) active-parameter definition (3.4B single pass / 5.4B effective), (d) MindStudio's second article's 280 tok/s and "Qwen3-235B" claim, (e) llm-stats internal cached-price inconsistency and "best" mislabels in MindStudio.
- Unresolved conflicts: AA provider table context 262k vs 1M; 280 tok/s vs 98–102 tok/s; TrustTheBench 75 s latency / 45.7 min vs AA 52 s / 37.6 min; llm-stats cached price $0.01 vs $0.015. Mark [S] and use only as context; no spec decision depends on them.

Commands:
```bash
curl -s -L https://thinkingmachines.ai/model-card/inkling-2-mini/ -o tm_modelcard.html
curl -s -L https://artificialanalysis.ai/models/inkling-2-mini -o aa.html
curl -s -L https://www.mindstudio.ai/blog/inkling-2-mini-benchmarks -o mindstudio.html
curl -s -L https://www.mindstudio.ai/blog/inkling-2-mini-local-coding-model -o mindstudio2.html
curl -s -L https://llm-stats.com/models/inkling-2-mini -o llmstats.html
```
