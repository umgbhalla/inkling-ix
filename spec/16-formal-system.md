# 16 · Formal verification of the whole system (literal, machine-checked)

spec/04 lists theorems. This file states the ONE end-to-end theorem they must add up to, the proof chain,
and exactly what stays trusted. Status (2026-12-22): **first proofs machine-checked** in lean/spec (Lean v4.37.0, Mathlib b19a33db), only the standard axioms propext / Classical.choice / Quot.sound, no sorry:
S1 slot_lt / slot_injective / slot_surjective (bijection onto Fin(12+12T)), S2 window_safe + ring_tight, A4 sink_denominator, A3 shift_invariant.
Check: `cd lean/spec && lake build && lake env lean scripts/axioms.lean`.

## 1. The end-to-end theorem

~~~text
THEOREM ENGINE-CORRECT (EXACT mode)
  ∀ weights W (passing manifest check), ∀ token sequence x, ∀ plan π accepted by the planner,
  ∀ batch composition and schedule:
      bits( engine_π(W, x) ) = bits( cspec(W, x) )
  and sample( engine_π ) has exactly the distribution of sample( cspec )   (with spec decode)
  ASSUMING  A-MSL   the Metal compiler implements MSL semantics for our kernel subset
            A-GPU   the GPU implements the measured float rules (FTZ, RNE, MMA order) — probes/results/CLEAN.md
            A-SME   SME2 implements the measured rounding (fused fp32, RNE pair for f16, round-to-odd bf16)
            A-OS    macOS memory, Metal command ordering and shared events behave as documented
            A-LEAN  Lean kernel; A-RUST rustc for host code

THEOREM CSPEC-MEANS (L0)
  cspec(W, x) = round-trip of model_ℝ(W, x) through the stated rounding points, and
  model_ℝ is the Inkling-2 architecture (refmath.md) — the link to "what Thinking Machines trained"
  is NOT provable: it is checked by tests against SGLang/transformers outputs (L3).
~~~

## 2. Proof chain (each arrow is a machine-checked proof or a named assumption)

~~~text
 model_ℝ (Lean, refmath)            ── D1–D6, A1–A8, S1–S3 algebra over ℝ
      │  rounding points inserted (proof: cspec = model_ℝ with ∘round at listed points, by construction)
      ▼
 cspec (Lean, executable, bit-level floats via FloatLib)  ── #eval golden vectors = ix-ref (tested, then proved for small ops)
      │  REFINEMENT per op: tile-DSL program ⟦k⟧ = cspec_op
      ▼
 tile DSL kernels (ix-kernels, our language with Lean semantics)
      │    proofs per kernel: index safety, race freedom, coverage (every output written once),
      │    reduction tree = cspec tree (→ R2 gives bit equality for any schedule/batch)
      │  CODEGEN: DSL → MSL, verified emitter or translation validation per emitted kernel
      ▼
 MSL source ── A-MSL (Apple compiler, closed) ──▶ AIR ──▶ GPU binary         ← TRUSTED, cross-checked by bit tests
      │
 host graph (Rust: plan, KV ring, slots, allocator, dispatch order)
      │    Anneal receipts (scalar, Profile v1) / Verus (allocator, slot map) / Kani (parsers)
      │    proof: dispatch DAG respects every data dependency; ring never overwrites a live key (S2)
      ▼
 engine_π
~~~

## 3. What is literally proved where

| Layer | Prover | Property | Covered by today |
|---|---|---|---|
| Model algebra | Lean + Mathlib | ℝ identities: softmax shift (A3), sink-as-denominator (A4), chunk merge (A1), band tiling (A5), bias gather (A7), far-key order (A8), Goodfire D1–D6 | spec only |
| Number formats | Lean (FloatLib) | Q1 NVFP4 products exact, Q2 MXFP8 range, bf16 RNE, round-to-odd for SME bf16 | spec only |
| cspec | Lean | executable bit-level spec; equals model_ℝ with rounding at listed points | spec only |
| Kernels | Lean (DSL semantics, like TensorLean for PTX) | bounds, races, coverage, reduction tree | spec only |
| Codegen | Lean | DSL → MSL emitter preserves semantics (or per-kernel translation validation) | **not specified before this file** |
| Schedules | Lean | R1, R2: same reduction tree ⇒ same bits for any schedule and batch | spec only |
| Host | Anneal / Verus / Kani | slot map, ring index, allocator, safetensors parser, dependency DAG | spec only |
| Sampling | Lean | L2 speculative decoding exact distribution; sampler uses cspec RNG stream | spec only |
| Hooks | Lean | H1–H5 hook laws | spec only |
| Compiler, GPU, SME, OS | — | **assumptions**, each backed by a probe that runs on every OS / Xcode update | probes exist for GPU/SME floats [M] |

## 4. Rules that keep it literal
- No `sorry`, no new `axiom` outside lean/Assumptions.lean; CI rejects both. Each assumption has a probe id.
- Float laws are hypotheses on finite inputs, never global axioms (spec/04).
- A kernel enters EXACT mode only with: DSL proof + emitted MSL hash + bit test pass on this machine fingerprint.
- An OS or Xcode update invalidates A-MSL/A-GPU evidence: re-run probes + full bit suite before EXACT is re-enabled.
- Every performance transform from spec/15 is either (a) a schedule change covered by R2, or (b) a rewrite with its own refinement proof. Otherwise it is FAST only.

## 5. First proofs, in order (smallest TCB-free wins first)
1. S1 visit/slot bijection, S2 ring sizing (pure Nat/Fin, no Mathlib floats).
2. A4 sink-as-denominator and A3 shift invariance over ℝ.
3. A1 chunk merge, A5 band tiling.
4. Q1 NVFP4 exactness by finite enumeration (decide).
5. R2 schedule invariance for a reduction tree datatype.
6. DSL core semantics + the first kernel (rel-bias band, K-RELBIAS) end to end.

## 6. Needs approval
Installing elan + Lean v4.37.0 + Mathlib cache (≈ 5–8 GB in ~/.elan and lean/.lake). Anneal needs an x86_64 Linux VM (decision D7).
