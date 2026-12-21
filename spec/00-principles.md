# 00. Principles

## The exactness ladder

Floating-point addition is not associative, so "lossless" must be stated precisely.
Every optimisation, mode and plan carries exactly one label.

| Level | Meaning | Evidence |
|---|---|---|
| **L0 exact-ℝ** | Equal to the spec when every number is a real number | Lean proof |
| **L1 bit-exact** | Bit-identical to C-mode (our spec with every rounding point fixed) | Lean proof that rounding order is preserved, plus bitwise tests against the CPU reference |
| **L2 distribution-exact** | Same output distribution as plain sampling | Lean proof (speculative decoding) |
| **L3 bounded** | Error provably below a stated bound | Lean proof of the bound; small ops only |
| **L4 measured** | Changes the model; accuracy cost measured | KL, top-1, perplexity, evals; never proved lossless because it is not |

Rules:
- **Exact mode** may only use L0+L1 (+L2) transformations. It is the default.
- **FAST mode** may use L4 transformations; each one is named in the run manifest with its measured cost.
- Research results are only ever computed in exact mode unless the figure says otherwise.
- C-mode vs the original CUDA kernels cannot be proved (those kernels are the only definition of the model). That gap is measured against reference dumps and reported as a band.

## Readability laws

1. One op per file. A file reads top-to-bottom like its equation in refmath.md, with the equation number in a comment.
2. Each Metal kernel has a CPU twin in the same crate, same name, same rounding order.
3. Crates are small and single-purpose. A crate depends only on crates below it (spec/02-modules.md).
4. No macros that hide control flow. No trait towers. Plain structs and functions.
5. Model structure (48-visit graph, slots, shapes) is data emitted once from Lean, never re-derived in Rust.
6. Every number in docs carries a tag: **[M]** measured, **[S]** spec/source, **[E]** estimate.
7. Debug features are separate compiled plans, never runtime branches on the hot path.

## Design laws

- **Bottom-up.** Numerics → tensors → weights → ops → visits → model → runtime → planner. Each layer is complete and tested before the next uses it.
- **One spec, three executions.** cspec (rounding rules) drives Metal kernels, the CPU reference and the Lean semantics.
- **Measure before optimising.** Every speed change is justified by the cost model and confirmed by a paired benchmark.
- **Overfit on purpose.** Shapes are compile-time constants. Tuning tables are keyed to this machine, macOS build and Metal compiler version.
- **Isolation of risk.** Private Apple APIs live in one quarantined crate behind a feature flag (spec/08-apple-private.md).
