# Verification gaps (GAP-VER-01, 02, 03, 04, 06)

Machine: Mac16,6 Apple M4 Max, 64 GiB, macOS 26.5.2 (25F84), arm64; rustc/cargo 1.97.0 (2d8144b78 2026-07-07) [M]. Date: 2026-12-21.
Scratch kept outside repo: `/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode/ix-gaps` (16 GiB total; no PATH/home edits except cargo-anneal installed under scratch `anneal-install/`). Tags: [M] measured, [S] source read, [E] estimate, [unverified].

## GAP-VER-01 — Anneal install / receipt on this Mac

Status: closed (documented failure: needs x86_64 Linux; no arm64-darwin toolchain).

- Repo: https://github.com/google/anneal (HEAD `694bbfacf0d2e21181de4801a125525951070bff` cloned 2026-12-21) [S]. License: `BSD-2-Clause OR Apache-2.0 OR MIT` (`trusted/cargo-anneal/Cargo.toml`) [S]. Crates.io `cargo-anneal` 0.2.0-alpha.19, updated 2026-12-16 [S].
- `cargo install cargo-anneal --version 0.2.0-alpha.19 --locked --root <scratch>/anneal-install`: exit 0, 36.1 s wall, binary `cargo-anneal` installs and runs on arm64 macOS [M]. `cargo-anneal --version` -> `cargo-anneal 0.2.0-alpha.19` [M].
- `cargo-anneal verify --request trusted/cargo-anneal/assets/scalar/request.json` (from clone): `[FAIL] VERIFICATION FAILED (tool_failed in phase capture-tool, exit 2)`: `cannot inspect .../anneal-install/bin/anneal-rustc-capture: No such file or directory` [M].
- `cargo-anneal setup`: `error: the downloadable alpha toolchain requires x86-64 Linux with glibc` [M]. No receipt produced on this Mac.
- Primary-source confirmation: `docs/alpha.md:10-22` says verifier checks `x86_64-unknown-linux-gnu` Profile v1 only; crates.io package metadata `[[package.metadata.exocrate]] os="linux" arch="x86_64"`; GitHub release asset `anneal-toolchain-linux-x86_64.tar.zst` (917,168,534 bytes) is the only toolchain asset (no darwin/arm64) [S]. Issue #988 (aarch64-darwin `nix build .#omnibus-archive` fails: missing `-lz`/`-liconv`, host-target capture test, macOS `realpath` trailing-slash) is open, closed_at null [S].
- Verdict: CLI crate builds on macOS arm64, but capture/verify needs the x86-64 Linux toolchain bundle; use an x86_64 Linux VM/container (e.g. `docker --platform linux/amd64`; OrbStack/Colima/Lima present on this Mac) or a Linux host [S]. Rosetta cannot run the Linux ELF bundle. No x86_64 Linux VM run was attempted (toolchain archive is ~917 MB and download throughput observed ~0.4–2 MB/s) [M estimate].

## GAP-VER-02 — Accepted Rust subset (from docs/alpha.md)

Status: closed. Source: `docs/alpha.md` (in clone) at lines 199-290, 2026-12-21 [S]. Two profiles; default capture is Profile v1 (pointer-free scalar), Profile v2 is experimental borrowed-slice/raw-pointer mode.

| Construct | Profile v1 (default) | Profile v2 (experimental) |
|---|---|---|
| Scalar types | `bool`, `char`, integers `i8..i128`/`isize`/`u8..u128`/`usize`, `()`, `!`, `core::cmp::Ordering`, `(T,bool)` overflow pairs, fieldless crate-local enums, `Infallible` [S alpha.md:209] | Adds owned-data structs/arrays/tuples, payload enums, `Option`/`Result`/`ControlFlow`, `Vec`/`Box`, ranges, `&T`/`&mut T`/`&str`/`&[T]`, single-level `*const/*mut`, `NonNull` [S alpha.md:234] |
| Structs | Refused (all `struct` owners refused except Profile v2; alpha.md:209,213) [S] | Non-generic & concrete generic crate-local structs without `Drop`, interior mutability, packed/simd; self-recursive through `Box`/`Vec`; layout from rustc [S alpha.md:234-236,435-458] |
| Fields | Refused: no place projections of any kind [S alpha.md:210] | Supported on owned-data structs, tuples, arrays, payload enums/Option (reads, writes, borrows, drop elaboration) with overlap restrictions; structs with reference fields only as locals/args/returns [S alpha.md:236,289-417] |
| Indexing | Refused: place projections refused [S alpha.md:210] | `usize` indexing and `ConstantIndex` on arrays and dereferenced slices; slices assignment/reads; range ops via closed-set `CoreCallOp` (`Index/IndexMut<Range<usize>>` etc.) [S alpha.md:236,237] |
| Slices / refs / pointers | Refused: no `&T`, `&mut T`, `&[T]`, arrays, raw pointers [S alpha.md:209] | `&T`/`&mut T` single-level (bounded nested `&&T` locals), `&str`/`&mut str`, `&[T]`/`&mut [T]`, raw pointers not mixed with refs in same body; raw-ptr methods closed set (`add`, `read_unaligned`, `write_unaligned`, `copy_*`, `NonNull::*`) [S alpha.md:234-237] |
| Loops / control flow | `Goto`, `SwitchInt`, calls: scalar `while`/`loop` lowers to these and is in-profile; `for`/iterators need iterator traits/refs and are refused [S alpha.md:211, inferred from table] | Same plus `?` on Result/Option, match/downcast, slices/arrays; no closure/trait-object [S alpha.md:237] |
| Functions / deps | Single lib/bin crate, no required normal/build deps; non-generic intra-crate calls and concrete monomorphic generic instantiations (512 instances / chain 32); no closures, trait objects, `unsafe fn` calls; `extern "C"` no_mangle exports captured with caller obligations [S alpha.md:211-213] | Adds crate-local PartialEq/PartialOrd/Clone/Box/Vec/alloc drops (closed set), `Option`/`Result`, limited `CoreCallOp`s; mixed ref+raw-ptr body refused; paged/payload enum limits; no universal `lean-miri` correspondence yet [S alpha.md:234-240] |
| Crates/unsafe/FFI | Crate has no normal/build deps; `--allow-stdlib-crate core` opt-in taints receipt; `unsafe fn` calls refused; inline asm refused [S alpha.md:211-213] | Same; no aliasing model; `--panic abort` opt-in changes panic contracts [S alpha.md:237-240] |
| Generic/instantiation requests | `scope` selected_unit with `instantiations` types incl. arrays/slices/refs/raw pointers/structs/enums; concrete monomorphization only [S alpha.md:105-195] | Same; generic types lowered when concrete [S alpha.md:234] |

Dotted line: `docs/alpha.md:16-22` still labels alpha Stage 0, un-audited TCB, x86_64 Linux glibc target only [S].

## GAP-VER-03 — FloatLib, TorchLean, TensorLean, VeriTile

Status: partial (all exist and metadata matches description; FloatLib build reached 8465/9150 modules before time-boxed interruption; others metadata/feasibility only, not built).

| Repo | Head [M git clone] | License [S repo API] | Lean pin [S lean-toolchain] | Key deps [S lake-manifest] | Key theorems/scope [S README/THEOREMS.md] | Build on v4.37.0 [M/S] |
|---|---|---|---|---|---|---|
| lean-dojo/FloatLib | `734ff6d1f4af854013a31762dcd1bac24c702954` | MIT | v4.37.0 | Mathlib `b19a33db3379` (matches spec/04), plus plausible/importGraph/proofwidgets/aesop/Qq/batteries/Cli | ExecFloat.Proof.{add,sub,mul,div,sqrt,fma}_eq_spec (executable op equals reference); conversions `spec_iff_eq_run`; binary/IEEE/posit/decimal/P3109 rounding & error bounds; special-function bounds; `roundoff` tactic | Toolchain matches. `lake exe cache get` 1m58s; `lake build` running at 8465/9150 (92.5%) after ~7 min when interrupted (not complete); `.lake` 10 GiB (packages 7.6, build 2.4) -> feasible, expect >7 min cold build [M] |
| lean-dojo/TorchLean | `4da8d63bb7072b85f0b76188a965ed9668245e76` | MIT | v4.37.0 | Mathlib `b19a33db3379`, FloatLib `1f57cff33a33` (README says 4.5.0), other Mathlib deps | 7,360 theorem/lemma declarations in repo [M]; tensor/shape specs, graph IR semantics, autograd/optimizers, FloatLib-backed rounded arithmetic bridges; VNNLib/CROWN/interval certificates, LibTorch agreement contracts (`Agreement.abs_toReal_sub_le`, `toReal_reference_eq_roundAt`); trust boundary excludes CUDA/cuBLAS/PyTorch | Not built (time-box); README install: `scripts/lake.sh exe cache get && scripts/lake.sh build`; same Lean/Mathlib rev as FloatLib -> high feasibility, but needs own `.lake` (~7.6 GiB packages + build) and C/libtorch? build unknown [S/E] |
| TensorLean/TensorLean | `6d255d5dcb2ecf30fdbe3d6a91edb3d5ff33c6a2` | Apache-2.0 | v4.34.1 | none at root; `lean/lakefile.toml`, `specs/lake-manifest.json` (Mathlib?) | 4,674 theorem/lemma declarations in `lean/` [M]; PTX operational semantics, data-race freedom, termination, functional correctness within FP tolerance; README reports 2,078 kernel instances, 1,180 proved, 66 bugs (+6 Triton/TileLang/TileOPs) | Not on v4.37.0: pinned v4.34.1 [S]. Not built. Clone depth 1 lacks `proofs` submodule (`TensorLean.proof`); build requires v4.34.1 toolchain + submodule [S README/.gitmodules] |
| VeriInfra-Lab/VeriTile | `c24b7047c3a69ec0ab28771be476f829c280e1db` | MIT | v4.29.0 | Mathlib `8a178386ffc0` (v4.29.0) + Mathlib deps | Triton-style kernel DSL embedded in Lean; theorem surfaces `ComputeCorrect.Realizes_without_Rounding`, `ComputeCorrect.Post/General`, `ComputeRefine.Refines_without_Rounding`, `ComputeRefine.Realizes` (RoundingModel), `Spec.Real`, `lhs ≡[R] rhs`; FP equivalence rule-table admission experimental | Not on v4.37.0: pinned v4.29.0 [S]. Not built; separate older Mathlib [S docs] |

Notes: FloatLib/TorchLean use exactly `leanprover/lean4:v4.37.0` and Mathlib `b19a33db3379`, matching spec/04 line 53 [S]. `spec/04` invention "v4.37.0 + b19a33db" is verified against FloatLib manifest. TensorLean/VeriTile would need toolchain bump before reuse. No theorem was independently re-proved; claims are from docs/readme [S].

## GAP-VER-04 — Lean + Mathlib setup time/disk on this Mac

Status: partial (toolchain + Mathlib cache fetch + partial downstream build measured; Mathlib built from source not attempted; no project build completed due time-box).

Setup commands (scratch-only `ELAN_HOME`):
```
curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -o elan-init.sh
sh elan-init.sh -y --no-modify-path
export ELAN_HOME=<scratch>/elan; export PATH="$ELAN_HOME/bin:$HOME/.cargo/bin:$PATH"
elan toolchain install leanprover/lean4:v4.37.0
cd <scratch>/FloatLib && lake exe cache get && lake build
```

| Step | Wall time [M] | Disk [M] | Notes |
|---|---:|---:|---|
| elan init | < 5 s | ~1 MB | default toolchain `stable` pointed into scratch ELAN_HOME |
| Lean 4.37.0 arm64-darwin toolchain install | 1m41s | 3.3 GiB | `leanprover/lean4:v4.37.0`, commit 8ace68f13a4e... [S log] |
| FloatLib clone (depth 1) | seconds | 82 MiB | 2,972 files |
| `lake exe cache get` (Mathlib rev `b19a33db3379`) | 1m58s | `.lake/packages` 7.6 GiB (`mathlib` 7.2 GiB + aesop/batteries/etc.) | 9,211 files downloaded from cache.mathlib.org; network variable |
| `lake build` FloatLib (Mathlib cached, building FloatLib modules) | >7 min, interrupted at 8465/9150 (92.5%) | `.lake/build` 2.4 GiB at interruption; whole project 10 GiB; build overshoots 1.6 GiB while running | Timed out/time-boxed; not a completed build; expect slightly >7 min cold wall, likely fast when cached [E] |
| Full Mathlib from source (no cache) | not attempted | n/a | Not measured; cache path is recommended [unverified] |

Implication: one Lean project (Mathlib deps + build) needs ~8–10 GiB; toolchain 3.3 GiB shared. If 14 proof agents each clone Mathlib, 14×7.6 GiB ≈ 106 GiB [E] — share one `MATHLIB`/Lake cache or serialize Mathlib fetch. `lake exe cache get` is network-heavy (9211 files) though only 2 min here.

## GAP-VER-06 — Host-proof alternatives on macOS arm64

Status: partial (Verus, Kani, Charon+Aeneas installed and exercised on minimal examples [M]; Creusot docs/licence checked only, not installed [S]).

| Tool | Role | macOS arm64 availability | Licence | Test on this Mac (2026-12-21) | Maturity/notes |
|---|---|---|---|---|---|
| Verus | Rust verification (Z3) | Prebuilt `verus-0.2026.12.20.7c69201-arm64-macos.zip` (32 MiB) [S gh release] | MIT | Downloaded/unzipped; `./verus --version` OK; example with `requires/ensures` -> `2 verified, 0 errors` in 1.75 s wall; deliberately wrong postcondition -> `postcondition not satisfied`, 1 error [M] | Turnkey binary, includes `z3`; works immediately |
| Kani | Rust model checker (CBMC) | Prebuilt `kani-0.68.0-aarch64-apple-darwin.tar.gz` (104 MiB) [S] | Apache-2.0 | Unpacked; `kani-driver` needs rustc-private dylib for pinned `nightly-2026-08-21`; installing that toolchain into scratch `RUSTUP_HOME` (1.1 GiB, 1m10s) then running with `DYLD_LIBRARY_PATH=<toolchain>/lib:<...>/rustlib/aarch64-apple-darwin/lib` -> `VERIFICATION:- SUCCESSFUL`, 0.032 s for assume/assert harness [M] | Standalone archive has @rpath pointing at `/Users/runner/.rustup/...`; normal `cargo kani setup` or default rustup toolchain install avoids manual DYLD hack. Works on arm64 macOS |
| Charon + Aeneas | Rust MIR -> LLBC -> Lean | Prebuilt `charon-macos-aarch64.tar.gz` (10 MiB) and `aeneas-macos-aarch64.tar.gz` (151 MiB), nightly-2026.12.21 [S] | Apache-2.0 (both) | `charon version` 0.1.343; auto-installed pinned `nightly-2026-11-25`; `charon rustc --preset=aeneas -- --crate-type lib add.rs` -> `add.llbc`; `aeneas -backend lean -dest out add.llbc` -> `out/Add.lean` in 1.01 s [M]. Generated Lean not typechecked (would need its Lean/Charon libraries) | Both are nightly prereleases (no stable release); pinned rust nightly with rustc-dev/llvm-tools/miri; charon+Aeneas pipeline works on arm64 macOS |
| Creusot | Rust -> Why3 (Coma) | No GitHub release assets; install from source with `./INSTALL`, opam/OCaml + Why3 + provers; guide mentions macOS with `brew install flint mpfr` [S] | LGPL-2.1 | Not installed (no opam/why3 on machine; install takes local opam switch + prover downloads) | Mature project (v0.16.0, Dec 2026) but not turnkey on macOS; needs opam/provers; not tested [S/unverified] |
| Anneal | Rust -> Lean (alpha) | Not on arm64 macOS (see VER-01) | BSD-2/Apache-2.0/MIT | Fails verify on macOS; needs x86_64 Linux | x86_64 Linux only |

Recommendation for host proofs if Anneal is unavailable: Verus for quick assertions/contracts and Kani for bounded model checking are immediately usable [M]; Charon+Aeneas->Lean is usable to generate Lean models but generated proofs/typing environment need setup; Creusot requires opam setup; all still need an x86_64 Linux VM only for Anneal itself.

## Links
- https://github.com/google/anneal ; https://github.com/google/anneal/blob/main/docs/alpha.md ; https://github.com/google/anneal/issues/988
- https://github.com/lean-dojo/FloatLib ; https://github.com/lean-dojo/TorchLean ; https://github.com/TensorLean/TensorLean ; https://github.com/VeriInfra-Lab/VeriTile
- https://verus-lang.github.io/verus/ ; https://github.com/verus-lang/verus/releases ; https://github.com/model-checking/kani/releases ; https://github.com/AeneasVerif/charon ; https://github.com/AeneasVerif/aeneas ; https://guide.creusot.rs/installation.html
