```text
id:         R-PERF2-IXLEAN-KERNELS
level:      L4 (design/feasibility; no runtime)
module:     ix-research / ix-kernels
status:     closed
owner:      research subagent (ix-lean request)
depends:    ℓWEIGHT-ENTROPY, HEAD-SCREEN, spec/17, spec/18, spec/01, lean/spec/IxSpec/BlockCode.lean, NoLoss.lean
produces:   probes/results/PERF2-IXLEAN-KERNELS.md
acceptance: bit-exact codec layout/byte estimate + GEMV benchmark plan; 6-bit screen bound/FP hazards + GPU probe/fallback/kill plan; brief prior-art survey; no GPU execution, no existing files edited, no commits
branch:     —
```

# R-PERF2-IXLEAN-KERNELS — findings

Status: **closed** (research only). Full detail, byte tables, pseudocode constraints, risks,
and citations: `probes/results/PERF2-IXLEAN-KERNELS.md`.

- **No GPU run performed**; no existing repo files modified; only this packet card and
  `probes/results/PERF2-IXLEAN-KERNELS.md` written. All numbers tagged [M]/[S]/[E].
- **M4 block code:** math layout is fixed in `lean/spec/IxSpec/BlockCode.lean` (top-exponent
  in `w` bits + 8 raw sign/mantissa bits; exact for every 16-bit word incl. NaN/-0,
  `decode_encode`/`encode_lt`), but byte layout is **not** fully specified: 64-weight block
  only in `bf16_entropy.py`; script header is 12 bits (8+4, comment wrongly says 3-bit
  width); no bit order, header packing, row/offset table, partial-block, or raw-escape rule.
  Proposed concrete layout: 2-byte block header (top 8, w 4, flags 4), 64 B sign+mantissa
  plane + `w` uint64 exponent bitplanes (`8w` B; equivalent to `encode`), per-row header
  table + payloads + uint32 row offsets, 16 B row alignment. Header parse: 145 tensors ≥1 MB,
  3.5027 GB raw, 27,364,608 blocks, 723,264 rows; realistic **~2.58–2.59 GB/token** vs 2.563
  ideal / 3.503 raw (16-bit header +0.0137 GB, row table +0.0029 GB, alignment +~0.01 GB;
  don't use per-block offsets: +0.1095 GB). Covers dense+unembed only; experts are
  NVFP4/MXFP8 (1.839 GB) and remain untouched. Benchmark plan: CPU bit-exact roundtrip all
  65,536 patterns + full-file check; Metal `K_raw` vs `K_code` same fixed f32 accumulation
  order, bitwise output gate, shapes N/K = 2304/2304, 3072/2304, 2304/3072, 1024/2304,
  unembed 200058/201024×2304, expert-like 2304/1152, 1152/2304, plus >64 MB buffer to escape
  SLC; interleaved A/B; keep if weighted `T_code ≤0.85 T_raw`, kill if ≥1.00 or large-shape
  regression. Risks: decode ALU ~8–12 ops/weight, unaligned/variable rows, w=8 expansion
  130 B, NaN/±0 preservation, implicit bfloat-cast miscompile, SLC distortion.
- **6-bit head screen:** Cauchy–Schwarz bound `|h·(w−q)| ≤ ||h||·||w−q||`, rounds up e_i and
  adds screen + production f32 accumulation error; realistic table 0.360 GB (8-bit scale),
  **0.3745 GB with fp16 scale** (recommended; 1872 B rows, 16 B-aligned), 0.403 GB f32 scale.
  **Critical correction:** HEAD-SCREEN proxy h are unit norm, but final `model.llm.norm.weight`
  RMS is 5.57 (L2 267.4) [M read-only], so real ||y||₂≈250–270 [E]. Bound E_i at 6 bits is
  ~5.9 logits, comparable to logit std, so real candidate counts are likely 10³–10⁴ rows,
  not 1; bytes still likely good (0.36–0.43 GB vs 0.922 GB). Must rerun on real activations
  (spec/18 first experiment). FP hazards: outward rounding of e/norm/E/lo/hi; `lo` downward,
  `hi` upward; keep ties (`hi ≥ lo`); NaN/Inf fallback; actual stored quantizer/scale dtype;
  CPU vs GPU rint/FMA bit match; softcap/Gumbel noise monotonicity with unknown fused/fast
  tanh (≤24 ULP fast); padded vocab −∞. GPU plan: stage S (6-bit screen) → reducer lo →
  candidate gather + full-row GEMV same accumulation order → cap/T/noise; fallback full head
  if candidates > C_fb or invariant fails; break-even C≈118–122k rows [E], practical C_fb
  tuned by gather latency. Expected best ~2× head phase; kill if real median candidates
  >~50k or speedup <1.15× or certificate margin pushes C≥C_be.
- **Prior art (brief web):** DFloat11 (Huffman BF16 exponent + GPU LUT decode), Unweight
  (per-tensor exponent palette + verbatim rows), NyoomFloat12 (12-bit fixed BF16 group),
  Page Parcels / ZFP shared-exponent bitplanes; CSV-Decode, certhead, vLLM RFC #75643,
  Certunda, verified int8-head work (Cauchy–Schwarz/interval pruning, survivor recompute,
  production-rounding certificates). No Metal implementation found in repo/web search.

**Next:** (1) CPU codec conformance/byte accounting + freeze layout; (2) CPU real-activation
head-screen probe across 3/4/5/6/8 bits, scale dtypes, p99 candidates/row errors; (3) only
then one short `ixprobe` GPU lease for the two interleaved kernel A/B suites.
