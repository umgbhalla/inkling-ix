```text
id:         R-GF-01
level:      L4
module:     ix-interp
status:     closed
owner:      research-subagent
depends:    —
produces:   probes/results/GF.md (full post extraction + one reproduction card per figure)
acceptance: Full post incl. appendix/footnotes read; every figure/experiment/dataset/setting extracted with citations
branch:     pk/R-GF-01
```

# Findings (tags: [S] post/figure read [M] local arithmetic [E] inference [unverified])

- Full Goodfire post "Interpreting Inkling 2 Mini" (Lee, Krishnamurthy, Merullo, Balsam, Lubana; 2026-11-20) read: 298,235 B HTML, 27,151 chars extracted incl. Appendix, footnotes, citation [S].
- 9 figures + 1 unnumbered gap experiment extracted into cards in `probes/results/GF.md`:
  - F1–F3 architecture diagrams (block sums, depth-wise + cross-loop attention).
  - F4 decomposition: x=Σ α_i r_i v_i, v_i=Σ o_w, x′=Σ c_w (current c_w=κ⊙αr o_w; prev c_w=γ⊙β r^[t−1] o_w), share s_w=(c_w·x′)/‖x′‖²; 13,233 tokens / 400 FineWeb docs; recency in depth-wise; later loops prefer Block 3 over Block 2; Block 3 almost always reads itself previous loop [S].
  - F5 depth-wise writer-reader cosines: 3,538,944 writers (24 layers×147,456 MoE neurons) × 56 depth-wise readers (31 attn + 24 MoE + 1 output) = part of 368,050,176 pairs (104 readers incl. 48 cross-loop); top 0.001% → |cos|≥0.30 → 3,490 pairs combined; concentration at last layers of blocks (GF L6/L12/L18) [S].
  - F6 cross-loop writer-reader: 48 readers (12 looped layers × u_Q,K,V,MoE); writer GF L18 dominates (~1,720 pairs, mostly block 3/L13 readers) [S figure].
  - F7 d2027 outlier: RMS-normalized mean +32.4, ~46% squared norm; surges at GF L18 end of Block 3 loops 1/2 (MoE ≈ +82 loop1, +45 loop2; attn ≈ +16/+30), negative spike loop 3 (MoE ≈ −45, attn ≈ −30); 13,233 tokens / 400 FineWeb docs [S figure/text].
  - F8 cross-loop block attention panels (Loop2/3 · Layer 7/13) with approximate percentages (e.g. Loop2 L7 prev-loop B3 40% L18 etc; cross-loop 69% B3 vs 17% B2); exact values not tabulated [S figure].
  - Gap analysis u·δ layer13 loop2: d2027 contributes 17/19/11/6% for u_Q/V/K/MoE; top 5 coordinates 60/62/32/30%; top 5 in top 15 RMS norms [S].
  - F9 lenses (logit, tuned, Jacobian, coda) on 1,250 FineWeb eval docs; tuned trained on 23,750 docs; metrics top-50 inclusion of final output token + mass on model top-50; tuned/coda strong, logit weak except final layers; footnote says metrics unsuitable for J-lens yet J-lens plotted [S].
- Architecture appendix extracted: d=2304, B1 L1–6, B2 L7–12, B3 L13–18 (looped T=3), B4 L19–24; v0=RMSNorm(embed); depth-wise softmax over v̂=v/RMS(v); cross-loop m_s=Σ_{j∈{2,3}} β_j v̂_j[t−1]; z=P[RMSNorm(x);RMSNorm(m)], κ=1−tanh(Fz), γ=tanh(Gz), x′=κ⊙x+γ⊙m, P∈R^{64×2d}, F,G∈R^{d×64}; final depth-wise mix over v0..v4 then RMSNorm+unembed [S].
- Known unknowns/missing settings: model variant (not stated; likely instruct by release timeline), FineWeb subset/shards/revision, BOS/truncation/readout positions, weight dequantisation/dtype for cosine, exact numeric tables, tuned-lens hyperparams/J-lens details, d2027 index base, seeds/variance [S/unverified].
- Goodfire layer numbering: GF layer N = code L(N−1); GF loop t = pass p=t−1; GF L13 loop2 = L12.p1 = visit 24; GF L18 = L17 [S].
- Full citations/URLs/figures/commands in `probes/results/GF.md`.
