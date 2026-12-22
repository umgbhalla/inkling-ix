# 04. Verification

Full theorem statements and red-team corrections: docs/research/PLAN_FINAL.md §5.

## Boundary

This is the plan, not the state. Proved so far, among others: slots, rings, softmax identities, 4-bit rounding, sum order, the head screen and drafting. Not proved yet: the decomposition and the hook laws. Nothing has gone through Anneal. Current list: [What is proved](../docs/PROOFS.md#what-is-proved).

~~~text
proved in Lean       model structure, index maps, decode tables, softmax algebra over ℝ,
                     decomposition algebra over ℝ, hook laws, speculative decoding distribution
proved by Anneal     small pure scalar-integer Rust functions (Profile v1: slots, ring index, nibble index on scalars).
                     Functions over slices/arrays/structs need experimental Profile v2 and their receipts carry the
                     "experimental Profile v2 MIR semantics" assumption. All receipts are for x86_64-unknown-linux-gnu MIR
                     (Linux VM here), not the aarch64-apple-darwin binary
                     [S https://github.com/google/anneal/blob/main/docs/alpha.md L11-30, L199-230; https://github.com/google/anneal/issues/988]
bit-tested           every Metal kernel vs ix-ref C-mode (exhaustive where finite, randomized + grid otherwise)
measured             C-mode vs fp64 (X64) vs CUDA dumps; every FAST-mode knob
trusted (TCB)        Lean kernel, Anneal trusted/ core, Metal compiler, GPU hardware, macOS
~~~

## Theorems

### Structure and indexing
- **S1 visit/slot bijection.** For any pass count T, (layer, pass) ↦ visit and ↦ cache slot are bijections onto Fin(12 + 12T); agree with SGLang at T = 3.
- **S2 ring sizing.** For chunk C and speculative depth k, ring size ≥ 1023 + C + k gives every query exactly its window [i−1023, i]; one less admits a counterexample.
- **S3 chunked conv.** Chunked short-conv with 3 carried rows equals unchunked causal conv.

### Numerics
- **Q1 NVFP4 block product exact.** Every E2M1 code × finite E4M3 scale is exact in fp16 and bf16.
- **Q2 MXFP8 exact given range.** x · 2^(e−127) exact in f32 when normal; in fp16 iff e in range R16 (checkpoint scan certifies which layers).

### Attention and softmax
- **A1 chunk-partial softmax with sink.** Left fold over absolute-aligned 256-key chunks seeded by the sink partial equals softmax over keys ∪ {sink}, times V.
- **A2 relative bias window.** Bias applies iff 0 ≤ i − j < 1024.

### Model algebra (Goodfire)
- **D1 attn-res linearity.** Attention-residual mix is Σ c_n S_n with c_n = π_n r_n, Σ π_n = 1.
- **D2 block sum.** Every stored block = Σ layer outputs + Σ rounding residuals ρ (identity by definition of ρ; ρ is measured).
- **D4 decomposition.** x′ = Σ_w c_w + c_ρ for every reader stream at every visit; shares sum to 1. Exact over ℝ; rounding share measured, partially bounded (B4a).
- **D5 pass isolation.** Pass p depends on earlier passes only through the message bank of p−1 and pass-p KV/conv slots.
- **D6 ranges.** Over ℝ: κ ∈ (0,2), γ ∈ (−1,1), ‖k̂‖ ≤ θ, ‖q̂‖,‖r̂‖ ≤ θ·τ on global layers; float corollaries with 1-ulp slack and closed intervals.

### Schedules (what makes speed provably free)
- **R1** Reduction order is irrelevant over a commutative monoid (ℝ level).
- **R2 schedule and batch invariance.** Two schedules with the same per-element reduction tree give bitwise-equal outputs (given race freedom and the SIMD/MMA determinism assumptions, which are tested; MSL leaves the simdgroup_matrix element-to-thread mapping, simd_sum order and accumulator precision unspecified, and an all-half accumulator accumulates in fp16 [unverified, base M4], so R2 needs the MMA accumulator pinned to float and a measured order [S MSL v4.1 §2.4, §6.8, §6.9; https://github.com/v-code01/silent-fp16]). Corollary: batching, plan switches and chunk grouping are bit-neutral.

### Sampling
- **L2 speculative decoding.** Rejection sampling with any drafter yields exactly the target distribution (finite distributions, standard Leviathan/Chen argument).

### Hooks
- **H1** taps leave non-tap outputs unchanged. **H2** erasing hooks gives the original program. **H3** substituting a value by itself is identity (up to sign of zero for SAE splice). **H4** a change at (t, v) cannot affect earlier positions or earlier visits. **H5** cone patching with state snapshots equals a full rerun.

## Floating-point model in Lean
Scalar typeclass with instances: ℝ (proofs), Float64 (executable check), Bits (C-mode via FloatLib), Interval (bounds).
Float laws used are typeclass hypotheses restricted to finite inputs (no axioms; red-team issue on −0 and ∞ − ∞).

## Toolchains
- lean/spec: leanprover/lean4:v4.37.0, Mathlib rev from FloatLib's manifest (b19a33db).
- lean/anneal: Anneal's pinned toolchain (leanprover/lean4:v4.35.0), separate lake project. Of the cited libraries only FloatLib and TorchLean share lean/spec's v4.37.0 / mathlib b19a33db; VeriTile (v4.29.0), TensorLean (v4.34.1), Hesper (v4.28.0), VerifiedGPU (v4.25.0-rc2) are reference only [S https://github.com/google/anneal/blob/main/docs/semantics/PROFILE_CARD.md; lean-toolchain files of each repo].
- Anneal is alpha; its trial decides scope. Fallbacks: Verus or Kani for host code, exhaustive aarch64 checks for scalar code.
