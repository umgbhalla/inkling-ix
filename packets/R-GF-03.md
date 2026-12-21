```text
id:         R-GF-03
level:      L4
module:     ix-interp
status:     partial
owner:      research-subagent
depends:    —
produces:   probes/results/GF.md §2 (settings card) + §5 missing list
acceptance: Model/prompts/tokens/truncation documented from post; unknowns flagged; contact list for user
branch:     pk/R-GF-03
```

# Findings (tags: [S] post read [M] derived [E] inference [unverified])

- Model: post says only "Inkling 2 Mini"; does not say instruct vs base or revision. Likely Instruct `thinkingmachines/Inkling-2-Mini` because post date 2026-11-20 = Instruct release; HF Base released 2026-12-11 [S HF Base README]; inference [E]. `spec/06` "instruct model" is unsupported assertion — fix wording.
- Prompts/data: FineWeb documents; no prompt templates/chat; analysis uses 13,233 tokens from 400 FineWeb documents [S]; lenses eval 1,250 FineWeb docs; tuned-lens train 23,750 FineWeb docs [S]. FineWeb subset/config/shards/revision not stated [unverified].
- Tokens: 13,233 analysis tokens; 1,250 eval docs; 23,750 train docs [S]. 13,233/400 = 33.08 tokens/doc [M] — an average, not a truncation rule.
- Truncation/BOS/tokenizer/readout positions: not stated [S]. `PLAN_FINAL` D9 "first 33 tokens after BOS" and "sample-10BT 1–2 shards" are plan assumptions, NOT GF settings.
- Missing for exact reproduction (contact Goodfire user's call): model/revision, FineWeb subset/shards, tokenizer/BOS/truncation/readout positions, weight dequantisation/dtype for writer vectors, exact numeric tables, tuned-lens details, d2027 index base, seeds/variance.
- Status partial: settings card written; model/truncation cannot be closed from public artifacts.
