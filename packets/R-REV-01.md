```text
id:         R-REV-01
level:      L4
module:     docs/research
status:     partial
owner:      research-subagent
depends:    —
produces:   probes/results/REV-01.md (PLAN_FINAL full-read traceability report + correction list)
acceptance: All 1077 lines read; spec claims audited; corrections with file:line; sources cited
branch:     pk/R-REV-01
```

# Findings (tags: [M] measured/checked locally [S] source read [E] estimate [unverified])

- Full read of `docs/research/PLAN_FINAL.md`: 1,077 lines / 99,470 bytes [M]; all spec/00–13 + refmath read [M].
- Most spot-checkable claims verified [S/M]:
  - HF Base commit b733a3f… (2026-12-11); 1,244 tensors (header keys 1,245 incl. metadata); 19,526,019,168 B file; 19,525,870,752 B data [M].
  - Header dtypes: BF16 994, F32 154, F8_E4M3 48, U8 48; experts layers 0–19 U8 NVFP4, 20–23 F8_E4M3 MXFP8; w13/w2 shapes match refmath [M].
  - Per-expert bytes: NVFP4 4.479 MB, MXFP8 8.211 MB; per-layer non-expert 54.48/54.78 MB (global), +4.72 MB controllers on core visits; reproduces 2.72 GB dense / 1.84 GB experts / 0.92 GB unembed per token [M header-derived].
  - Config: 24 layers, loop core 6–18 T=3, gate_rank 64, is_varloop false, 20 local layers, 128 experts top-8, intermediate 1152, softcaps 4/25, route_scale 8, vocab 201024/200058, final softcap 30, d_rel 16, extent 1024, log-scaling floor 8192, alpha 0.1, eps 1e-6, vision 23 layers [M].
  - Base context 512K (`model_max_length` 524288; HF Base README); Instruct context 1M; Base eos 199999/pad 199998, no chat_template, generation temp 1.0 do_sample true; Instruct eos 200006 + mtp_config target_layer_ids [5,23,41,48] [M].
  - Local machine sysctl: macOS 26.5.2 25F84, Mac16,6, 12P+4E, L2 16MiB/4MiB, L1d 128KiB, 64GiB RAM, 16KB pages, 128B lines, wired_limit 0, FEAT_SME/SME2/BF16/I8MM=1, SME_F64F64/I16I64=1, SME_F16F16/B16B16=0 [M].
  - Upstream SGLang @ ffc106df verified: `inkling2_linear.py:234-250` uses_k_groups conditions; `kernels/ops/elementwise/inkling2_loop.py:220,227` split = tokens<=4096 / partial_groups; `inkling2_moe.py:406` act_scale; `models/inkling2.py:540-542` window rule; config `configure_loop` varloop guard [S].
  - mdx:14-17 platforms (no H100), mdx:89 varloop gsm8k 84.0% vs 88.5% and shared KV 90.0%, mdx:93 TP4/EP4, mdx:109 TP1/EP1 [S].
  - FloatLib lean-toolchain v4.37.0; mathlib rev b19a33db3379b26e9dd8e640ee93c4f0548fca0a / inputRev v4.37.0 [S].
  - Anneal docs/alpha.md Profile v1 refuses place projections (fields/indexing/deref), floats, structs/slices [S].
  - Goodfire post content/settings verified in probes/results/GF.md [S].
- Key discrepancies found:
  1. `refsrc/sglang/inkling2.py` (649 lines) is the corrupted concatenation warned about in PLAN_FINAL §2 (367 lines configs + truncated model tail from line 368); clean upstream `models/inkling2.py` is 682 lines; other 4 vendored .py + mdx byte-identical [M]. Local line 507 window vs upstream 542.
  2. PLAN_FINAL §2 errata not folded into spec/refmath.md (still v1): refmath line 75 omits tokens≤4096 rule; line 148 claims router uses 1024 K-groups (false for K=2304<2560/N=128); line 264 incomplete uses_k_groups conditions [M/S].
  3. Cross-ref errors: spec/13 line 325 says errata in §16 (actually §2); spec/04 line 3 cites §5 for red-team corrections (§5 theorems, §2 errata, §16 dispositions) [M].
  4. spec/04 over-asserts Anneal proof/TCB before GAP-VER-01/02/03; S2 ring formula (1023+C+k) marked proved while PLAN_FINAL calls it candidate; spec/02 says 1024+chunk+depth; D1 drops r_n>0; D4 drops x′≠0; D6 drops θ_qk vs θ_rel/value-norm/τ bounds; scalar instances (Float64/Interval) differ from PLAN_FINAL §4.4 [S].
  5. spec/01 "Dense storage bf16" omits F32 queries + gate.bias (0.991 MB F32 total; query+bias ~0.97 MB); PLAN_FINAL line 459 says ~0.5 MB [M]; "Exact-mode bf16 decode" mislabels NVFP4/MXFP8 expert storage; ~74 tok/s is [E].
  6. spec/03 F-LENS "Reproduces Goodfire figures on Base" over-claims vs plan §8.8 qualitative/no-ordering/absolutes-not-expected [S].
  7. spec/06 says Goodfire used "instruct model"; post does not state model (likely instruct by 2026-11-20 vs Base 2026-12-11 timeline) [S]; contract key shorter than PLAN_FINAL §8.4 [S]; missing GF settings/104 readers/3,490 pairs/d2027 stats [S].
  8. PLAN_FINAL §8.8 Data row presents FineWeb sample-10BT/shards/"first 33 tokens after BOS" as GF settings; post states only 400 FineWeb docs / 13,233 tokens and 23,750 train / 1,250 eval docs; 33.08 tokens/doc derived [S/M]; truncation/BOS unstated.
  9. spec/05 line 9 SME F32/B16F32/F16F32/I8I32 [M sysctl] not shown by sysctl; line 41 "4.48 MB per layer visit" ambiguous (per expert; 8 experts=35.8 MB; MXFP8 8.211 MB/expert) and assumes dedup kernel equal bandwidth (SRC-02 2610.34440) [M/S].
  10. spec/08/13 cite arXiv 2603.06728/2606.17090/2606.22283, maderix 5–9%, macmon, applegpu G16, SMEPilot without opening; tag [unverified]/[search-summary] [S].
  11. spec/12 "at most 2 heavy jobs" proposal not measured (GAP-INF-03 open); tag [E].
  12. packets/BOARD.md lists C-VEC but no packets/C-VEC.md card file [M].
- 12 concrete correction items recorded in probes/results/REV-01.md §3 (refmath, spec/01–06, 08, 12, 13, PLAN_FINAL data row, refsrc hygiene).
- Status partial because task forbids editing spec/ files; applying corrections is owner work (do not edit spec/13 here). All source artfacts/citations in probes/results/REV-01.md.
