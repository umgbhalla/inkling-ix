# Verification source family: notes

Reader: inkling-ix verification track (spec/04, spec/02 Anneal targets, GAP-VER-01..06, GAP-COM-05).
Date read: 2026-12-21. Author: research subagent (verification family).
Tags: [M] measured on this Mac, [S] primary source opened (URL or file:line), [E] estimate, [unverified] someone else's claim I did not check.
Local copies (untrusted downloads, scratchpad only): /private/tmp/claude-501/s/418748911588/scratchpad/verification/
(anneal_README.md, anneal_alpha.md, anneal_profile_card.md, anneal_issues.txt, anneal_tree.txt, clones/<owner>__<repo>/ shallow clones of the six Lean repos).

## 0. Bottom line

- Anneal does **not** run natively on this Mac today. The supported alpha host and capture target is `x86_64-unknown-linux-gnu` only; the Linux elaboration sandbox (bwrap / Landlock+seccomp) is Linux-only; the published toolchain archive is linux-x86_64 only; the aarch64-darwin Nix build fails (#988); native macOS support is an unmerged external PR (#971). [S]
- Practical route on this Mac: a Linux VM (lima/colima are installed [M], not running [M]). Either aarch64-linux VM + Nix `omnibus-archive` build (aarch64-linux is a declared flake platform [S]) with capture still targeting x86_64-unknown-linux-gnu, or x86_64 Linux under emulation/Rosetta using the released archive. Which works is **unknown** until tried.
- What Anneal accepts: Profile v1 = pointer-free scalar integers/bool/char/fieldless enums, no structs, no fields/indexing/deref, no floats, no generics except bounded monomorphic calls. Profile v2 (experimental, no universal lean-miri correspondence) adds slices, arrays, structs, refs, raw pointers, Vec/Box, Option/Result, `usize` indexing. **No floats in either profile.** [S]
- All six Lean libraries exist, have permissive licences (MIT or Apache-2.0), and were cloned [M]. Only FloatLib and TorchLean share our pin (Lean v4.37.0, Mathlib b19a33db) [S]. VeriTile (v4.29.0), TensorLean (v4.34.1), Hesper (v4.28.0), VerifiedGPU (v4.25.0-rc2) cannot be lake dependencies of lean/spec; they are reference reading only. LePallas: paper exists, **no public repo found**.
- Nothing was built (elan/lean/lake not installed [M]; benchmarks forbidden by task rules). GAP-VER-04/05 stay open.

## 1. google/anneal

### 1.1 Repo facts
- https://github.com/google/anneal — created 2026-11-24, pushed 2026-12-19, 4794 stars, description "Formal verification for Rust programs in Lean 4" [S gh api repos/google/anneal].
- Licence: GitHub API reports Apache-2.0, but README "License" section says `BSD-2-Clause OR Apache-2.0 OR MIT` (files LICENSE-BSD, LICENSE-APACHE, LICENSE-MIT); contributions under Google CLA; vendored lean-miri / minirust keep upstream licences [S README.md, root listing].
- Version: `0.2.0-alpha`, "Stage 0"; latest prerelease tag `anneal-v0.2.0-alpha.19` (2026-12-16) [S docs/alpha.md:11-30; gh api releases].
- Lean toolchain of Anneal's trusted core: `leanprover/lean4:v4.35.0` [S docs/semantics/PROFILE_CARD.md §1 table "Lean Toolchain (trusted/lean/lean-toolchain)"; docs/alpha.md "Bundled proof libraries" section ~line 588]. lean-miri pinned at dfb4ee6d, built on v4.35.0 [S PROFILE_CARD.md].
- Rust pins: `stable = "1.100.0"`, `nightly = "nightly-2026-09-30"` [S ci/pins/rust-toolchains.toml]. (Older issues cite nightly-2026-05-31; pin has moved — repro steps in issues may be stale.)
- Release assets: toolchain archives are `anneal-toolchain-linux-x86_64.tar.zst` only; `ci-engine-*` releases carry aarch64/x86_64 *linux-musl* CI engines (not the verifier toolchain) [S gh api repos/google/anneal/releases?per_page=10].
- README: alpha warning "not yet a trustworthy oracle for program correctness, it is a useful oracle for program bugginess"; TCB = rustc-to-MIR capture, boundary/spec auditing, orchestration+receipt integrity, mechanized MIR semantics; proofs replayed in independent kernels (nanoda, con-ron) for Lean v4.35.0+; Linux-only elaboration sandbox; specs live out-of-line in Lean modules (inline Rust-syntax spec lowering in tools/anneal-spec/ is untrusted, roadmap) [S README.md].
- Agent skill: `cargo anneal skill` prints bundled SKILL.md; companion skills spec-authoring, proof-scaling, boundary-audit [S README.md "Agent skills"].

### 1.2 Host / platform (GAP-VER-01)
- docs/alpha.md:11-30: "Today it verifies only a small, pointer-free scalar subset of Rust without returning calls (`x86_64-unknown-linux-gnu` Profile v1) ..." and "The developer alpha checks selected Rust functions or scalar crates on x86-64 Linux with glibc, such as Ubuntu 24.04." [S]
- docs/alpha.md ~line 40-48: Lean elaboration isolated by ExecSeal in Tier 1 `linux_bwrap` or Tier 2 `linux_landlock_seccomp`, "failing closed when unavailable unless `--allow-unsandboxed-elaboration` is passed" (which taints the receipt); rustc runs as caller; "supply a separate isolated execution environment ... on non-Linux hosts". [S]
- Install path A (source): `nix build .#omnibus-archive` then `cargo run -p cargo-anneal -- setup --local-archive target/omnibus-link` then `verify --request trusted/cargo-anneal/assets/scalar/request.json` [S docs/alpha.md "Try a proof", lines 50-60]. Nix is **not installed** here [M `command -v nix` → missing].
- Install path B (published): `cargo install --locked cargo-anneal@<version>; cargo anneal setup` [S docs/alpha.md "Install a published alpha", ~line 813]. `setup` downloads the exocrate archive pinned in the crate's Cargo.toml metadata, which lists only `os = "linux", arch = "x86_64"` [S issue #1016 body quoting published Cargo.toml].
- flake.nix declares platforms x86_64-linux, aarch64-linux, x86_64-darwin, aarch64-darwin (with Lean lock triple `arm64-apple-darwin`) [S flake.nix `platforms = {` block].
- CI has a Stage-2 `platform-arm64` job running clippy, sandbox unit tests and sandbox-escape tests on ARM64 (Linux; uses bwrap) [S ci/checks/platform_arm64.py]. This suggests aarch64-linux host is at least exercised for the sandbox; whether a full verify on aarch64-linux works is **unknown**.
- **#988** (open, rnewman, 2026-12-10) aarch64-darwin `nix build .#omnibus-archive` fails: (1) `ld: library not found for -lz` (rustc-capture needs zlib+libiconv buildInputs on Darwin, flake.nix:285); (2) test `unwind_cleanup_block_in_family_fails_closed` fails with "unsupported target `TargetTuple("aarch64-apple-darwin")` during capture" — i.e. **capture rejects the aarch64-apple-darwin target**; (3) macOS `realpath(3)` returns Ok for "regular_file/." so `InputResolver::canonicalize` (trusted/rustc-capture/src/lib.rs:671-674) accepts "real/top.rs/" — test panics at lib.rs:1050; 188 passed / 2 failed after the -lz fix. Side note: ci/check_todo.sh:45 breaks under macOS bash 3.2 `set -u`. No comments. [S https://github.com/google/anneal/issues/988]
- **#971** (open **PR**, external author tyrchen, 2026-12-09): native aarch64-apple-darwin support with Tier-2 "macos_seatbelt" sandbox via sandbox-exec, Mach-O parser, dyld residency check, admits `aarch64-apple-darwin` capture target. Only activity: CLA bot failure then "I signed it". Not merged. [S https://github.com/google/anneal/pull/971]
- **#2** (open, joshlf, ci): "Validate installed archives and Darwin package portability" — macOS ARM build selects Lean by Nix platform prefix; lock uses `arm64-apple-darwin` vs Nix `aarch64-apple-darwin`; Darwin archive dependency closure unvalidated on an ordinary macOS host. [S https://github.com/google/anneal/issues/2]
- **#990** (open): Btrfs /nix/store breaks PT_INTERP/DT_RUNPATH runtime-dir admission and the Nix rustc-capture tests. Relevant only if the Linux VM uses Btrfs; lima default disk is ext4 [E, not checked]. [S https://github.com/google/anneal/issues/990]
- **#1117** (open): packaging cargo-anneal for Nixpkgs — not available yet. [S]
- Local tool inventory [M, `command -v`]: docker, colima, lima present; colima "is not running"; nix, elan, lean, lake, orb, utmctl, podman missing; cargo + rustup present.
- **Verdict GAP-VER-01:** native macOS = no (documented + #988 + capture target refusal). Linux VM = the only documented path. Receipt not produced (would need VM + Nix or x86_64 Linux; not attempted under task rules).

### 1.3 Accepted Rust subset (GAP-VER-02)
Source: docs/alpha.md §"Stage 0 / MIR Profile v1: supported vs. refused" (lines 199-216) and §"Experimental MIR Profile v2" (217-554) [S]. Capture forces `-Zmir-preserve-ub -Zmir-opt-level=0` (alpha.md:201-203).

| Construct | Profile v1 (locked lean-miri correspondence) | Profile v2 (experimental) | Source |
|---|---|---|---|
| Integers i8..i128, u8..u128, usize/isize (64-bit), bool, char, (), !, Ordering | yes | yes | alpha.md:209 |
| Fieldless crate-local enums (non-generic, size==tag) | yes | yes | alpha.md:209 |
| Floats (f32/f64/f16) | **refused** | not listed as added; PROFILE_CARD lists a `float` type-classifier tag but alpha v2 table has no float support | alpha.md:209; PROFILE_CARD.md |
| Structs | refused | owned-data crate-local structs w/o Drop, no packed/simd, rustc layout | alpha.md:209; v2 Types row |
| References &T/&mut T, slices, arrays [T;N] | refused | single-level refs, slices of owned data, fixed arrays | alpha.md:209; v2 Types row |
| Raw pointers, NonNull | refused | single-level *const/*mut to plain data; top-level NonNull | v2 Types row |
| Tuples | only (T,bool) overflow pairs | general tuples | alpha.md:209; v2 |
| Option/Result/payload enums | refused | supported (rustc layout) | v2 |
| Vec<T>, Box<T> | refused | owned handles; closed CoreCallOp set (vec_new, vec_push, vec_index, ...) | v2; issue #986 variant list |
| Place projections: fields, indexing, deref | **refused** | field, ConstantIndex, `usize` index projections on arrays and deref'd slices | alpha.md:210; v2 Statements row |
| Aggregate rvalues | refused | array/struct/enum aggregates, Repeat | alpha.md:210; v2 |
| Loops | yes (Goto/SwitchInt CFG); proofs via bundled Anneal.LoopInv | yes | alpha.md:211, :577-580 |
| Calls | direct intra-crate, monomorphic; bounded generic instantiation (512 instances, chain 32) | plus closed core/alloc CoreCallOps | alpha.md:211 |
| Panicking asserts (BoundsCheck, DivByZero, ...) | admitted; failing assert faults `.unsupported` | overflow Assert terminators select v2 | alpha.md:211, :212 |
| unsafe fn callees | refused at entry | (see table) | alpha.md:211 |
| Closures, trait objects, indirect calls, uninstantiated generics | refused | refused | alpha.md:211-212 |
| Statics, thread-locals, inline asm, unions | refused | refused | alpha.md:211-212 |
| Atomics/UnsafeCell | refused | open issue #894 (support in v2 requested) | community-index #894 title |
| Crate dependencies | none allowed (except SHA-pinned `--extern` rlibs in selected-unit captures; broken for transitive deps #969) | same | alpha.md:212; #969 |

Inline spec lowering (`#[anneal::spec]`, untrusted tools/anneal-spec): rejects `NonZeroUsize`, generic structs/impls (even `E = usize` default), `Option`/enums, `&self` receivers, tuples, `&usize` params; accepts `bool`, `()`, fixed-width ints, non-generic file-local structs (struct signatures need Profile v2 `--capture-json` under v1/v2-module formats); expression surface rejects closures, tuple `let`, enum patterns, prefix `*`, paths [S https://github.com/google/anneal/issues/1120, tag anneal-v0.2.0-alpha.19]. Out-of-line Lean specs remain the main route.

Cargo shortcut `--manifest-path` refuses: workspace/package `[profile.*]`, `[lints]`, `[workspace.lints]`, `[patch]`, `cargo-features`; `.cargo/config` tables beyond alias/term/doc/cargo-new/future-incompat-report; user-level `[build]` in $CARGO_HOME (#1015); `rust-toolchain` files in $TMPDIR ancestry [S alpha.md "The --manifest-path shortcut fails closed..." paragraph; #967; #1015]. `--request request.json` remains available.

### 1.4 Open defect issues read (GAP-COM-05)
All open issues titled `[defect]` plus the ones named in the gap, read in full via gh api (bodies + comments) [S, file anneal_issues.txt]. 125 open issues total [S gh issue list].

| # | Title (short) | What it says | Affects us? |
|---|---|---|---|
| 988 | aarch64-darwin omnibus build fails | see §1.2 | **Blocker** for native Mac; forces VM |
| 971 (PR) | native macOS + Seatbelt | unmerged, CLA only | would remove blocker if merged |
| 2 | Darwin package portability | Darwin archive unvalidated | same |
| 987 (3 comments) | anneal-mir-eval v1 stepper faults on Assert | `tools/anneal-mir-eval/src/eval.rs:1100-1108` routes every `Terminator::Assert` to "unmodeled", so any v1 function with `x / 16` fails 100% of mir-eval probes; maintainers discussing fix in draft #370 | only the untrusted evaluator/probe tool, not verify; our ring/slot math uses div/rem by constants → don't trust mir-eval probes until fixed |
| 986 (1 comment) | mir-eval can't deserialize CoreCallOps | 52, later 73 missing variants (num_saturating_sub, ptr_byte_add...) between Lean MirAst (161 ctors) and mir-eval ir.rs (88) | same tool; saturating ops in our code break probes |
| 1086 | audit rejects proof importing Init.Data.BitVec.Lemmas | `List.foldr.eq_def` differs from clean sysroot → valid SymTree proof refused | bit-unpack proofs that want BitVec lemmas: use bundled `Anneal.BitVec` instead |
| 1018 | prelude ergonomics | `obtain` unavailable in bundled module style; `Trusted.MirSemantics.getElem?` shadows core | proof-authoring friction |
| 1017 | capture refuses core::cmp::max on derived-Ord enum | also derived PartialEq takes &self → forces SpecsV2 | avoid derived Ord/PartialEq on enums in verified fns |
| 423 | capture refuses `<usize as Ord>::min` | default trait method not resolved | **direct hit**: ring/page math uses min/max — write explicit `if` |
| 892 (bug) | 2-variant enum tag is Primitive::Bool on newer nightly | capture rejects every 2-variant enum incl. Result | pinned nightly may avoid; avoid 2-variant enums/Result in verified fns until fixed |
| 1016 | release tag ships zeroed exocrate pin | git tag vs crates.io differ | install from crates.io, not from tag source |
| 1015 (1 comment) | --manifest-path refuses user `[build]` | e.g. rustflags debuginfo | mbx or sccache-style config would trip it; use request.json |
| 967 | shortcut refuses workspace lints/profile | regression since alpha.16 | our workspace will have [profile.release] → use request.json |
| 969 (1 comment) | --extern fails on transitive deps (E0463) | staged dir not passed as -L dependency= | verified code must live in a dependency-free crate |
| 990 | Btrfs runtime dirs | Linux VM filesystem matters | pick ext4 VM disk |
| 978 | route tryBranchResult via vtable-aware ops | v2 `?` operator plumbing | avoid `?` in verified fns |
| 1023 | str::lines() refused | `std::str::Lines` unsupported type | no string parsing in verified code (safetensors JSON header parse cannot be verified) |
| 1120 | inline spec lowering type gaps | §1.3 | write specs out-of-line in Lean |
| 1121 | zerocopy dogfood pin bump fails closed | E_ANNEAL_SAFETY_DOC_MISMATCH | none |
| 896 | PhantomData in v2 | requested | avoid PhantomData markers in verified types |

## 2. Lean libraries (GAP-VER-03)

Method: `gh api repos/<r>` (licence, dates), raw `lean-toolchain` + `lake-manifest.json`, README, shallow `git clone --depth 1` into scratchpad, `rg` counts [M]. "sorry" counts are word-occurrence counts in .lean files including comments/docstrings (upper bound, not proof holes). Nothing was built.

| Library | Repo (HEAD read) | Licence | Lean | Mathlib | .lean files | Scope | Usable as lean/spec dep? |
|---|---|---|---|---|---|---|---|
| FloatLib | https://github.com/lean-dojo/FloatLib (734ff6d1, 2026-12-19); arXiv 2609.19352 | MIT [S LICENSE] | v4.37.0 [S] | b19a33db (inputRev v4.37.0) [S] | 2353 [M] | IEEE binary/decimal, posits, P3109, OCP MX, NVFP4, E4M3/E5M2/E2M1, FTZ modes | **yes** (it defines our pin) |
| TorchLean | https://github.com/lean-dojo/TorchLean (4da8d63b, 2026-12-17); arXiv 2602.22631 | MIT | v4.37.0 | b19a33db | 1568 | typed tensors, NN layers, AD, reduction orders, roundoff, safetensors I/O, LibTorch CUDA/ROCm runtime | yes (same mathlib; depends on floatlib 1f57cff3 = FloatLib 4.5.0, 2026-12-16) |
| TensorLean | https://github.com/TensorLean/TensorLean (6d255d5d, 2026-12-08); proofs in TensorLean/TensorLean.proof; arXiv 2612.05654 | Apache-2.0 | v4.34.1 (lean/lean-toolchain) | d13f23b7 (v4.34.1) + lean-smt + cvc5 + lean-auto | 176 | PTX semantics, race-freedom/termination/functional correctness of NVIDIA kernels | no (toolchain skew; PTX-only) |
| VeriTile | https://github.com/VeriInfra-Lab/VeriTile (c24b7047, 2026-12-21); arXiv 2612.23724 | MIT | v4.29.0 | 8a178386 (v4.29.0) | 1269 | Triton-subset DSL in Lean, Real/FP equivalence theorem surfaces | no (toolchain skew); design reference for our tile DSL |
| Hesper | https://github.com/Verilean/hesper (38fba720, 2026-08-30) | Apache-2.0 | v4.28.0 | none (LSpec, doc-gen4) | 442 | Lean shader DSL → WGSL (Dawn → Metal/Vulkan/D3D12) or PTX; verified AD; op fusion | no; runs on Metal via Dawn (closest to our hardware) |
| VerifiedGPU | https://github.com/bkase/verified-gpu (226aa7df, 2025-11-08) | MIT | v4.25.0-rc2 | 7e5b7078 | 14 | graded-effect type system for race-free WebGPU kernels; certified Blelloch scan WGSL emission | no; small, idea source for race-freedom of our kernels |
| LePallas | **no public GitHub repo found** (gh search "LePallas" empty; arXiv abs page has no code link) — paper arXiv 2612.14168 only | unknown | unknown | unknown | – | TPU Pallas/Mosaic MLIR: tiling, VMEM, async DMA race freedom, JAX equivalence | n/a. Related but different: pengchengneo/PallasLean (NOASSERTION licence) |

### 2.1 FloatLib — what it actually proves [S README.md, TRUST.md, FloatLib/Floats/THEOREMS.md]
- `float_decide` proves closed decidable FP statements by kernel rewriting; covers nearly all IEEE 754-2019 ops on binary and decimal, posits, P3109, OCP MX and NVFP4 quantizers (README "What you can work with").
- `#refines Profile.flushToZero, Profile.ieee754 in e2m1` example: kernel proves FTZ does **not** refine IEEE in E2M1 (`0 + 1/2 = 0` under FTZ) (README "Specs for whatever comes next"). Directly relevant to Q1/FTZ parameterisation in spec/04.
- `Model.cast_add_cast / cast_sub_cast / cast_mul_cast`: for narrow formats with `narrow.Extends wide`, compute in wide then cast back is bit-identical to the narrow op, incl. signed zeros/under/overflow; premises decided `by decide` for **binary16 and bfloat16 through binary32**, E4M3/E5M2 through binary16 (THEOREMS.md:528). This is the theorem we need for "bf16 add/mul computed in f32 then rounded" C-mode equivalence (single op only — not for fused chains or dot products).
- `FloatFormat.Extends` decidable: proves binary16, bfloat16, E4M3, E5M2 embed into binary32/64; refutes binary16 into bfloat16 (THEOREMS.md:522).
- Native `Half`/`BFloat16` carriers: narrowing/widening/NaN normalisation proved; **arithmetic in host binary32 then rounded is tested, not formally verified** (README). So an executable Bits instance must use the software model, not the native carrier, if it is to be "proved".
- Limitations: full IEEE 754-2019 conformance not proved (`is754version2019 = false`); clause 9.2 special cases partly definitional (README "Limitations").
- Trust: only propext / Classical.choice / Quot.sound; `tests/checks/trust-surface.sh` rejects sorry/axiom; independent checkers (con-ron, leanchecker, nanoda) run on proofs-by-evaluation (TRUST.md). [rg found 9 "sorry" word hits and 2 "axiom" hits, both in comments/docs — consistent with this, [M]].
- Block/NVFP4 files present: FloatLib/Floats/Formats/OCP/MX/Standard/ErrorBounds.lean, Numerics/Quantization/Block/{Dot,Policy,Working}.lean, Floats/Formats/Block/{Stored,Roundoff,Codecs}.lean [M rg].

### 2.2 TorchLean [S README]
- "TorchLean uses Lean 4.37.0, Mathlib v4.37.0 and FloatLib 4.5.0" ("Versions and coverage").
- Every ordered reduction takes an explicit reduction order (left fold default; pairwise, blocked, split, stride, halving, reverse); coverage and depth are proved; `#reduce_order (split 4 (stride 2 leftFold halving) leftFold) 16` prints depth 6 ("Precision and roundoff"). This is exactly the vocabulary for spec/04 R1/R2 (reduction-tree identity) and for describing Metal simdgroup reduction trees.
- `roundoff` tactic proves absolute/mixed error bounds for code written over any scalar, for every IEEE format at once.
- Reads/writes safetensors in Lean; loads HF/MLX checkpoints via name maps; element types incl. float8 formats.
- Runtime GPU path = LibTorch CUDA/ROCm only; no Metal/MPS in README (one mention of "metal/mps" only in home_page/installation/index.md [M rg]). CUDA kernels, cuBLAS, LibTorch are "runtime providers" — trusted, not verified ("Proofs and trust boundaries").

### 2.3 VeriTile [S README, documents/SemanticCaveats.md]
- Typed Triton subset via `triton { ... }` macro; theorem surfaces `ComputeCorrect.Realizes_without_Rounding` (kernel vs real spec) and `ComputeRefine.Refines_without_Rounding` (kernel vs kernel, writes-equality outside scratch); abstract `RoundingModel` (round : FloatDType → ℝ → ℝ, round_real, round_idem).
- FP equivalence uses an admitted rule table R (e.g. ADD-COMMUTE); `#print_fp_assumptions` lists admitted rules; LogExp and SoftmaxReciprocal use explicitly admitted *experimental* rules, backed by GPU sampling + CPU replay ("two gates").
- Semantic caveats: exact semantics over `WithBot ℝ`; `tl.int*` ↦ `Int` (no width/overflow/wrap); pointers are `RegionName × Nat` cell offsets; partial functions (log, sqrt) total on ℝ — "theorem about VeriTile's mathematical algorithm semantics", not hardware conformance.
- Artifact check: `lake build` ∧ no sorry ∧ axiom whitelist (scripts/check-artifact.sh). Environment: Lean v4.29.0; comparator/landrun on Linux.

### 2.4 TensorLean [S README]
- Verifies compiled **PTX** against tensor-level specs: data-race freedom, termination, functional correctness "within floating-point tolerance", all inputs/launch configs/schedules via a symbolic happens-before graph.
- Evaluated 2,078 kernel instances across 143 kernels (FlashAttention-2/3/4, DeepGEMM, Liger): proved 1,180 correct, found 66 bugs in 888 instances + 6 in Triton/TileLang/TileOPs = 72 bugs, all reported. Bug table read in full (73 table rows) — see §4 traps.
- NVIDIA-only (PTX); nothing for Metal/AIR. Uses lean-smt/cvc5 (extra TCB).

### 2.5 Hesper [S README]
- Lean shader DSL (ShaderM IR) → WGSL (Dawn native → Metal/Vulkan/D3D12) or CUDA PTX; "Verified AD" (Differentiable typeclass); `VerifiedOpFusion` proves fused kernels equal unfused spec.
- Claims "BitNet b1.58 (2B) WebGPU ✅ 125 TPS on M4 Max" [unverified].
- Contains `axiom RoPE_WIP : Unit` (Hesper/NN/Attention/RoPE.lean:25) and `axiom RMSNorm_WIP : Unit` (Hesper/NN/Normalization/RMSNorm.lean:25) [M rg] — WIP placeholders, i.e. RoPE/RMSNorm not verified. Last push 2026-08-30 (stale relative to others).

### 2.6 VerifiedGPU [S README]
- Graded-effect semantics: typing `HasGrade` under `for_threads` enforces per-phase pairwise-disjoint writes and no cross-thread RAW → race freedom between barriers.
- Main theorem `WGSL.CertifiedEmit_wgScan`: emitted WGSL Blelloch scan is race-free and its grade equals the spec grade up to normalization (fusing adjacent non-empty phases, never across barriers). 14 .lean files; inactive since 2025-11-08.

### 2.7 LePallas [S arXiv 2612.14168 abstract via export.arxiv.org API]
- Lean 4 framework verifying TPU Pallas kernels on Mosaic MLIR: (1) parse IR to AST and prove tiling/VMEM rules and DMA race freedom against a Lean model of TPU grids/VMEM/async DMA; (2) functional equivalence vs JAX reference via two encodings. Code: **not found** [M gh search]. Licence unknown.

## 3. Alternatives for host proofs (GAP-VER-06, reading only, nothing installed)
| Tool | macOS arm64 binaries | Licence | Lean link | Source |
|---|---|---|---|---|
| Verus | yes: `verus-<ver>-arm64-macos.zip` in release 0.2026.12.20 / rolling 0.2026.12.21 | MIT | no (Z3/SMT) | gh api repos/verus-lang/verus/releases |
| Kani | yes: `kani-0.68.0-aarch64-apple-darwin.tar.gz` (2026-09-16); install guide lists aarch64-apple-darwin | Apache-2.0 | no (CBMC) | gh api releases; model-checking.github.io/kani/install-guide.html |
| Aeneas (+Charon) | yes: `aeneas-macos-aarch64.tar.gz`, `lean-build-aeneas-arm64-apple-darwin24.6.0.tar.gz`, `charon-macos-aarch64.tar.gz` (nightly 2026-12-21) | Apache-2.0 | **yes**, Lean backend toolchain v4.36.0 (backends/lean/lean-toolchain) | gh api releases |
| Creusot | no release binaries (source; v0.16.0 2026-12-02) | **LGPL-2.1** (conflicts with MIT/Apache-only policy D11) | no (Why3) | gh api |
Maturity on this Mac remains **[unverified]** until installed; binaries existing ≠ working.

## 4. Traps for our engine (from sources above)
1. int32 offset overflow in attention/KV kernels at ≥2^31 elements (FA2 #3096/#3162/#3245, FA3 #3151/#3192/#3266/#3269/#3270, FA4 #3166, Liger #1570/#1659/#1731/#1733 `_attn_res_fwd_kernel` (attention residuals!), via TensorLean README table). Our 512K global context × 8 KV heads × 128 dim = 2^29 elements per layer-visit; across 8 global visits and batch, byte offsets pass 2^31 [E arithmetic].
2. Empty / zero-length edge cases: FA3 #3184 divide-by-zero when no batch has a key; DeepGEMM #530 OOB when all context_lens == 0; FA3 #3142 empty page table OOB; FA2 #3246 0-column block_table.
3. Split-KV combine bugs: FA3 #3243 `num_splits == 1` returns without writing out/LSE; FA2 #3190 LSE stored past end when rows not multiple of block; FA2 #3004 early-return corrupts LSE.
4. KV append outside window: FA2 #3239 / FA3 #3136 new K/V rows not appended when no query attends to them — exactly our SWA-1024 ring + speculative/chunked prefill case.
5. Masked-row NaN: FA2 #3191 NaN out / inf LSE when a row has masked keys and scale ≤ ~8.15e-39; Liger #1660 NaN when first block of logits all -inf. Our sinks mitigate but the chunk-fold must be seeded correctly (spec/04 A1).
6. FP16 under/overflow of E8M0 scales in MX upcast (Triton #12226) — our MXFP8 layers 20-23 (spec/04 Q2 range condition).
7. Grouped-GEMM partial last block writes into next group (DeepGEMM #514) — MoE expert-grouped GEMM with ragged M.
8. Anneal-specific: `<usize as Ord>::min` refused (#423), derived Ord max refused (#1017), 2-variant enums/Result refused on new nightlies (#892), workspace profile/lints refuse shortcut (#967), user [build] refuses (#1015), transitive --extern breaks (#969), mir-eval probe false-faults on asserts (#987) and saturating ops (#986). macOS realpath "file/." accepted (#988) — a general pitfall for any path canonicalisation in ix-weights.
9. Receipts certify x86_64-unknown-linux-gnu MIR, not our aarch64-apple-darwin binary (alpha.md:11-30; #988 shows capture refuses aarch64-apple-darwin). usize width is 64 on both, but cfg(target_*) code differs → verified functions must be cfg-free and target-independent.
10. FloatLib native Half/BFloat16 arithmetic is tested-not-proved; using it as the "Bits" instance silently weakens the ladder.

## 5. Spec corrections
- spec/04-verification.md:10 "proved by Anneal — small integer Rust functions (slots, rings, bit unpack, header offsets)": only pure scalar functions on integers fall in Profile v1 (locked correspondence). Anything taking slices/arrays/structs (bit unpack over `&[u8]`, header offsets over a byte buffer, block tables) is Profile v2: experimental, receipts carry the "experimental Profile v2 MIR semantics" assumption, no universal lean-miri bridge [S alpha.md:217-230; README footnote 4]. And receipts are for x86_64-linux MIR, produced in a Linux VM.
- spec/02-modules.md:45 ix-weights "Anneal target: Header parsing": safetensors header is JSON text; Anneal refuses str iterators (#1023), floats, and external crates (#969, alpha.md:212). Only the integer offset arithmetic (given parsed numbers) can be an Anneal target.
- docs/research/PLAN_FINAL.md:956 (D11) "Anneal Apache-2.0": Anneal is `BSD-2-Clause OR Apache-2.0 OR MIT` [S README License]. Also LePallas licence: no repo found (still unknown); TensorLean Apache-2.0, Hesper Apache-2.0, VerifiedGPU MIT, TorchLean MIT [S LICENSE files].
- spec/04-verification.md:54 "lean/anneal: Anneal's pinned toolchain": that toolchain is leanprover/lean4:v4.35.0 [S PROFILE_CARD.md], ≠ lean/spec v4.37.0 — confirms two separate lake projects; shared integer defs must be duplicated (PLAN_FINAL R12 already says this).
- spec/13-research-gaps.md GAP-COM-05 "Why": "#1120 inline spec lowering rejects Option/generics/tuples" is right but also NonZeroUsize, &self, &usize; and #1120 is labelled enhancement not defect.

## 6. What I could not do
- No build/install of anything (task rules: no long benchmarks; Lean/elan absent; Nix absent; VM not started). GAP-VER-01 receipt, GAP-VER-04 build time, GAP-VER-05 difficulty, GAP-VER-06 [M] comparison: not done.
- Did not read every one of 125 open Anneal issues — read all 12 defect-labelled/titled + #1120, #1121, #967, #969, #1023, #1117, #896, #1012, #895, #2, #971 (PR). Titles of the rest in docs/research/community-index.md.
- One GitHub search for TorchLean timed out once and was retried successfully.
