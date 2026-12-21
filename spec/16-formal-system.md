# 16 · Formal verification of the whole system (literal, machine-checked)

spec/04 lists theorems. This file states the ONE end-to-end theorem they must add up to, the proof chain,
and exactly what stays trusted. Status (2026-12-22): **first proofs machine-checked** in lean/spec (Lean v4.37.0, Mathlib b19a33db), only the standard axioms propext / Classical.choice / Quot.sound, no sorry:
S1 slot_lt / slot_injective / slot_surjective (bijection onto Fin(12+12T)), S2 window_safe + ring_tight, A4 sink_denominator, A3 shift_invariant, L2 rejection_exact (finite rejection sampling with residual resampling reproduces the target distribution exactly).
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
| Sampling | Lean | L2 speculative decoding exact distribution (`Speculation.rejection_exact`, finite residual resampling); sampler uses cspec RNG stream | `rejection_exact` proved over ℝ |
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

## 6. Recipe: turning a speedup idea into a proved claim

This is the operational version of the ladder. A speedup is only EXACT if it passes every gate
below; otherwise it is FAST/L4 and sold with measured accuracy cost.

1. **Classify before proving.** Write the transformation as one of: index/layout remap, same-order
   kernel fusion/regrouping, schedule/batch change with the same reduction tree (R2), protocol/state
   change (spec decode, cache rollback, hooks), or arithmetic change. Arithmetic changes (quantise,
   reassociate, lower precision) are L4 unless they are covered by a small-op L3 bound; do not try
   to prove them lossless.
2. **State the contract as a Lean theorem over the weakest structure that is true.**
   - Index/layout: functions over `Nat`/`Fin`; prove injectivity/coverage/order, e.g. `Slots`, `Ring`.
   - Fused/regrouped kernels: quantify over an abstract scalar operation (`add`, `mul`, `round`)
     with **no ring or associativity laws**. Then only "same operations, same order" is provable;
     this is exactly bit-exact under real BF16/FP32 rounding, NaNs and signed zeros. If a transform
     changes association or rounds at a new point, it fails this contract and is not L1.
   - Protocol/state: finite probability mass or state-machine invariants; e.g. L2 rejection
     sampling (`Speculation.rejection_exact`), rollback, checkpoint reuse.
   - Schedules: define the reduction tree and prove invariance under the declared schedule changes
     (locks/races/coverage are separate obligations); R2 then makes batch/plan switches bit-neutral.
3. **Bridge the theorem to shipped code.** A theorem about equations or a model proves nothing about
   a binary until one of these exists:
   - emit the kernel from a Lean DSL whose semantics are the theorem's model (verified emitter), or
   - translation-validate each emitted kernel against its Lean op spec, recording the emitted source
     hash; and
   - prove host control (slots, ring, DAG, allocator) with Anneal/Verus/Kani or equivalent.
   Where the bridge is absent, the theorem is a design proof and bit tests/differential dumps are the
   only evidence: state that honestly.
4. **Discharge the trusted boundary with probes.** Compiler, GPU float rules, SME rounding and OS
   ordering are named assumptions (`A-MSL`, `A-GPU`, `A-SME`, `A-OS`), each with a probe id and
   provenance. An OS/Xcode/driver change invalidates the corresponding evidence; re-run probes and
   bit tests before EXACT is re-enabled.
5. **Enforce the gates.** `lake build` with no `sorry`, no new `axiom` outside `lean/Assumptions.lean`,
   `scripts/axioms.lean` prints only the standard three; every EXACT transform carries the theorem
   name, emitted hash, bit-test result and machine fingerprint. Anything failing a gate is FAST and
   carries measured KL/top-1/perplexity in the run manifest.
6. **Measure the win.** Proofs show safety, not speed. Pair an interleaved benchmark against the
   unoptimised plan and label the number [M]; the proof is what lets the speed be reported as
   accuracy-free.

Realistic scope: index/layout, same-order fusion and schedule invariance are straightforward and
worth doing first. Protocol theorems (speculative decoding distribution, rollback) are the highest
leverage per line. Proving a whole binary is not realistic; proving the kernel algebra plus named
assumptions and bit tests is, and is what "proved speedup" should mean in this repo. Sparse attention
that drops nonzero keys and lower-precision or reassociated arithmetic are not provable-speedups at
all; treat them as L4 and measure.

## 7. Needs approval
Installing elan + Lean v4.37.0 + Mathlib cache (≈ 5–8 GB in ~/.elan and lean/.lake). Anneal needs an x86_64 Linux VM (decision D7).
