```text
id:         R-SRC-01
level:      L4
module:     docs/research
status:     closed
owner:      research-subagent
depends:    —
produces:   probes/results/SRC-01.md (cited benchmark tables + conflict resolution)
acceptance: Model card / AA / MindStudio / llm-stats fetched; conflicts cited and explained
branch:     pk/R-SRC-01
```

# Findings (tags: [S] source fetched [M] local check [unverified] snippet only)

- Fetched: Thinking Machines model card (233,809 B), AA model page (973,093 B), MindStudio blogs (107,226 + 108,125 B), llm-stats (302,190 B), AA release article/provider/comparison/DP/BA/TT snapshots [S].
- Conflicts are mostly version/date/definition drift, not random errors:
  - AA Intelligence Index: vendor card/AA release 20.1/20 (v5.0/v5.0.1, 2026-11-20) vs AA live **19** (v5.1, 9 evals) [S]; always cite version+date.
  - Active params: 5.4B active/token incl. 3 passes (MC, AA) vs 3.4B single-pass active (MindStudio/llm-stats) — definitional; MC note explains 3.4B + ~1.0B/pass = 5.4B [S].
  - Context: 1M Instruct (MC/AA-M/ls) vs AA provider table 262k (unresolved provider/stale entry) [S]; Base is 512K (HF-B) [S].
  - Speed: AA-M 98 tok/s; AA-C 102 tok/s; MindStudio Nov 24 280 tok/s (host/provider/date difference; unresolved conflict) [S].
  - Cost/time per AA task: release $0.59 / 9.0 min (Tinker prices + measured output speed, v5.0.1) vs live $0.71 / 37.6 min (AA-M), 35.0 min (AA-P), 36.1 min (AA-C), 45.7 min (TT) [S]; output tokens/task 152K release vs 221K live [S].
  - Cached input: $0.015/M (MC, AA, LS text) vs $0.01/M in LS header card (internal LS conflict) [S].
  - MindStudio "best" mislabels: SWEBench Verified 79.2% and SWEBench Multilingual 73.7% are marked **second-best** in MC (Beam 80.1% / 78.0%); MS-2 "ties Qwen3-235B" differs from MC comparator Qwen3.8-27B [S].
  - llm-stats rows are vendor-card self-reported values (e.g., OmniDocBench 0.93 = 92.8%, DeepSearchQA 0.85 = 85.3%); no independent rankings [S].
  - AA v5.1 eval list differs from MC v5.0 ("AA Index"); no mixing.
- Resolution: use separate version/date-keyed tables; context only (P3), no decisions depend on these. Full cited table and commands in `probes/results/SRC-01.md`.
