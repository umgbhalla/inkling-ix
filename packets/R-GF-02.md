```text
id:         R-GF-02
level:      L4
module:     ix-interp
status:     closed
owner:      research-subagent
depends:    —
produces:   probes/results/GF.md §1 (release audit with links)
acceptance: Yes/no on Goodfire code/data/SAEs/lens weights with links to orgs/post checks
branch:     pk/R-GF-02
```

# Findings (tags: [S] org/API/post checked 2026-12-21 [unverified] not checked)

- Answer: **No official Goodfire release** of code, data, SAEs, or lens weights for Inkling 2 Mini as of 2026-12-21 [S].
- Post links audit: only Thinking Machines announcement, NDIF Looped Lens Challenge, 7 reference papers, trust page, citation; no code/data/model/weights links [S].
- GitHub `goodfire-ai` org: 36 public repos, none Inkling (interpretability repos for R1, SAE manifold, param decomp, etc.) [S API]. `github.com/goodfire` is unrelated legacy account (8 repos 2016–2023); `goodfireai`/`GoodfireAI` = 404 [S].
- HF `Goodfire` org: 8 models / 4 datasets; none Inkling (Llama-3.3-70B SAE l50, Llama-3.1-8B SAE l19, DeepSeek-R1 SAE l37, SDXL-Turbo, Evo-2, gpt-oss-20b SAE, kimi-k3.1-monitors; datasets r1-collect, molmobot, reward-hack-data, BioReason-Pro-2) [S API]. `GoodfireAI` HF/API 404 [S].
- Goodfire directs readers to NDIF's Looped Lens Challenge (third-party, `ndif-team/looped-lens-challenge`) [S].
- Community (not Goodfire) artifacts exist but are not GF parity: mm1m1/inkling-2-mini-saes (Apache-2.0, 2026-11-27), loh0607/inkling-2-mini-tuned-lens (Apache-2.0), Rubixx982/looped-lens-weights (MIT), arihantbansal/inkling-looped-lens-v3 (MIT, 2nd NDIF challenge), SabaPivot/inkling2-mini-lens-translator (MIT), gzli929/inkling2-looped-lens-weights (MIT), enjalot/inkling-dual-coda-lens-v2, dataset garipovroma/inkling2-mini-readouts [S search/HF API/listing].
- Details/commands in `probes/results/GF.md` §1.
