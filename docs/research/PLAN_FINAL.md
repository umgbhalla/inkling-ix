# Inkling-2-Mini-Base on one M4 Max: master plan FINAL

**Date:** 2026-12-21. **Status:** plan only; nothing built. Supersedes /private/tmp/claude-501/s/418748911588/scratchpad/plan/PLAN_v1.md.

**How it was made.** PLAN_v1 (interp-first base, with the proof-first numerics and the speed-first byte budget grafted on) plus a red-team pass of 41 issues. Every accepted fix is applied in place; rejected or partially rejected issues are listed with a one-line reason in §16. Spot checks made today for this revision [M]:
- Inkling-2-Mini.mdx:14-17 lists B200/GB200, H200, RTX PRO 6000, RTX 5090 (no H100); mdx:93 data-center recipes are TP4/EP4; mdx:109 RTX PRO 6000 / RTX 5090 / DGX Spark run TP1/EP1.
- refsrc inkling2_linear.py:234-241: uses_k_groups requires CUDA capability major in (9, 10).
- refsrc kernels/ops/elementwise/inkling2_loop.py:220,227: split = tokens <= 4096; partial_groups = groups if split else 1.
- refsrc inkling_common/inkling2_moe.py:404-406: mega-MoE L2 act_scale = 6·448/(4·25·route_scale).
- refsrc srt/models/inkling2.py:542: returns window if DSPARK else window − 1.
- FloatLib (gh api, today): lean-toolchain = leanprover/lean4:v4.37.0; lake-manifest pins mathlib inputRev v4.37.0, rev b19a33db3379b26e9dd8e640ee93c4f0548fca0a.
- anneal docs/alpha.md:210: Profile v1 refuses place projections (fields, indexing, deref).
- mdx:89: on a varloop checkpoint, gsm8k 84.0% at 1 pass vs 88.5% at 3; shared KV 90.0%.

**Labels:**

| Label | Meaning |
|---|---|
| **[M]** | Measured on this machine, or parsed from checkpoint header/config, or checked today via gh api / local file |
| **[S]** | Stated by a cited source (spec, code, paper) |
| **[SR]** | Third-party self-reported benchmark |
| **[E]** | My estimate |
| unknown | Unknown |

Source keys: §14.

**Indexing used everywhere:**
- **Layers** 0-indexed L0..L23. Goodfire's "layer N" is L(N−1).
- **Passes** 0-indexed p ∈ {0,1,2}. GF "loop t" is p = t−1.
- **Visit** of (ℓ, p): prelude ℓ<6: v = ℓ; core: v = 6 + 12p + (ℓ−6); coda: v = 6 + 12T + (ℓ−18). 12+12T visits (48 at T=3).
- **Visit counts as functions of T:** global visits = 2 + 2T (L5, L23 once; L11, L17 per pass) = 8 at T=3; local visits = 10 + 10T = 40 at T=3; KV/conv slots = 12 + 12T [M-derived from layer list, HF-B config].
- Worked example: GF "layer 13, loop 2" = L12.p1 = visit 24. GF "layer 18" = L17, a *global* layer.
- GF d2027 index base is unknown: every d2027 experiment reports coordinates 2026 and 2027 (pre-registered, §8.8).

---

## 0. Thesis

Build a microscope that is also fast, not a fast server with hooks bolted on.

**One canonical numeric semantics (C-mode).** Defined once in a machine-readable op catalogue (cspec, §2), implemented in Metal, emulated bit-exactly by a Rust CPU emulator (ix-cemu), and later given Lean semantics by ITL. It fixes every rounding point, reduction tree and transcendental. Consequences:
- teacher-forced captures, generated tokens, batched runs and re-planned runs are bitwise identical on a fixed (OS build, Metal compiler, PSO set), or the manifest states exactly why not;
- every value the model computes has a name and can be captured or patched at zero cost when unused;
- every run replays bitwise on the same contract key (§8.4);
- every decomposition number comes with (a) a Lean proof of the **exact-ℝ identity**, (b) a **measured** rounding-residual share s_ρ reported in every figure, and (c) from Tier 1, a proved crude bound on |s_ρ| for the AR + bf16 partial-update path (B4a). It is not claimed that Lean "verifies the numbers"; Lean verifies the algebra the numbers rely on.

**Speed comes from the same artifact:** bit-preserving fusion, a header-measured byte budget, ~365 barrier groups per token [E], GPU-resident sampling. Model-changing speedups live in a separately named, KL- and eval-gated FAST mode that never feeds research results silently.

**What is proved, and where.**
- Lean: decomposition algebra over ℝ, pass isolation, online softmax (chunk-partial form), ring/slot index math, dequant exactness, hook laws over a small HookIR, dependency cone.
- Anneal: a Profile-v1 scalar crate (visit_of, cache_slot, ring arithmetic, bit-unpack) receipted from an x86_64-linux VM, with a spike in week 3-4 that decides whether Anneal is viable at all; larger host code goes to Profile v2 or Verus/Kani.
- Everything float-and-GPU is differentially tested: Metal vs ix-cemu bitwise; ix-cemu vs the Python X reference for drift; the Python S reference vs SGLang CUDA dumps for anchoring.

**Order of delivery [E].** Provisional research (MLX microscope + weight-only F5/F6) ~week 4; anchored reference science ~week 11; engine Goodfire reproduction on Base ~week 25; fast decode ~week 30; ITL and host proofs after.

---

## 1. Goals and non-goals

### Goals, with exit metrics (targets are [E] until M0/M2 measurements land)

**G1. Faithful.**
- Python S profile (SGLang-W4A4 emulation of the exact CUDA-day backend) vs CUDA dumps: per-site tolerances set from a dry run, top-1 and KL reported per prompt; gate thresholds fixed in M1 before the rental, not after.
- Engine C-mode vs ix-cemu: **bitwise** on every non-mma kernel and end to end (M3a/M3b gate).
- C vs X: measured in M2 on ix-cemu + Python X (top-1, KL, per-visit routing-flip rate) and reported as a band; the engine must fall within that band (it will, if bitwise to ix-cemu). No a-priori 99.5% / 1e-3 numbers: mlx-lm #2086 measured 497/505 top-1 (98.4%) and max logit error 5.3 vs a streamed FP32 reference [SR], so C-vs-X disagreement is expected by design.
- X vs S drift: measured and reported, not a gate.
- Capability baseline: pinned log-likelihood eval suite (§5.4 L5) on the reference in M2 and on the engine in M4.

**G2. Debuggable and deterministic.** Same contract key (pack hash, PSO hash set, OS build, Metal compiler version, GPU driver version), prompt, seed and intervention term give identical logits, KV bytes and conv-state bytes across batch composition (B ≤ 8), plan switches, hooks off vs taps vs identity-subst, and prefill vs decode (conditional on the P18 ladder, §8.4). Cross-OS replay is "within tolerance" unless bits re-verify.

**G3. Goodfire reproduction and extension on Base.** F4, F5, F6, F7, F8, gap analysis, F9 (logit, tuned, coda lens) reproduced qualitatively on Base, with causal tests of each correlational claim (§8.8). Instruct A/B is gated on the week-2 weight-cosine report or a user request (§8.8), and runs in M6.

**G4. Fast.** Targets are formulas evaluated after M0, with [E] aspirations:

| Mode | Decode target | Aspiration [E] | Prefill |
|---|---|---|---|
| C-mode | 0.8 × (Bytes_C / BW_eff + G·t_barrier)⁻¹ at 2K, B=1, with BW_eff (P1) and t_barrier (P7) measured | ≥ 60 tok/s | ≥ 0.8k tok/s at 4K, conditional on P18 ladder outcome |
| FAST | 0.8 × (Bytes_FAST / BW_eff + G·t_barrier)⁻¹ | ≥ 95 tok/s at 2K; ≥ 50 at 128K | — |
| Interp plan, unfused | — | — | ≥ 0.3k tok/s |

TTFT target for a 32-token prompt is restated after P7 and P18 (§7.3); aspiration ≤ 80 ms. Baseline to beat: mlx-lm PR #2086 on M4 Max 40-core, 39.3 tok/s decode, 933 tok/s prefill at 4K [SR]. Pivot point: if P17 shows fast-math-off or cspec polynomial transcendentals cost > 10% on a GEMV/elementwise microbench, decide D1 at that moment, not after M5.

**G5. Length-aware.** Plan = pure function of (L_in, L_out estimate, B, L_ctx, T, thermal state, display state, capture mode). Re-plans at the §7.3 thresholds; plan switches never change bits in C-mode.

**G6. Verified where it matters.** Tier-0 theorems (§5.2) have no sorry; integer VCs auto-closed for every generated kernel; the Anneal spike produces at least one receipt or a documented kill; ix-core-scalar receipted, ix-core-v2 receipted (Profile v2) or covered by Verus/Kani.

**G7. Own kernel language.** Lean-hosted tile DSL "ITL" with ℝ, Rnd and Bits semantics, checked against ix-cemu, emitting MSL for ≥ 3 kernel families within 10% of handwritten. Subject to the §4.1 kill rule.

### Non-goals (v1)
- Vision tower (0.637 GB on disk [M header]; not loaded).
- Multi-machine, CUDA serving, server-scale batching. **B ≤ 8 everywhere** (M-twins exist only up to 8; §6.5).
- Verified MSL compiler; bit-modelling simdgroup_matrix.
- End-to-end float error bounds over 48 visits (routing is discontinuous [S leangpu §3.5]).
- Spec decode as a default.
- Training beyond lenses, probes, SAEs/transcoders/crosscoders (E17–E19) and optionally a draft head.
- Raising iogpu.wired_limit_mb, sudo, or changing macOS update settings without explicit user approval.

---

## 2. Model math summary

Full bit-level spec: refmath v1, /private/tmp/claude-501/s/418748911588/scratchpad/plan/refmath.md (equations E1, A1–A6, L1–L28, Q1–Q6, X1–X6, O1–O4). Derived from SGLang ffc106df under /private/tmp/claude-501/s/418748911588/scratchpad/refsrc/ and .../goodfire/sglk/.

**Do not use** /private/tmp/claude-501/s/418748911588/scratchpad/sgl/inkling2.py: config and model files concatenated and cut at line 368 [M]. Use refsrc/python__sglang__srt__models__inkling2.py.

**refmath errata (to apply as refmath v1.1 in M1):**
- L23: the router (K=2304) does **not** use K-groups in SGLang; uses_k_groups needs capability major ∈ {9,10}, bf16, K ≥ 2560, N ∉ {1,2,4} [S inkling2_linear.py:234-250]. wq/wk/wv/gate (K=2304) also use plain cuBLAS.
- Controller down (K=4608): SGLang splits into partial groups only when tokens ≤ 4096; above that a single partial group [S inkling2_loop.py:220,227]. K=4608 in 1024 groups is 4×1024 + 512, not 4.5 groups.
- SGLang's trees are therefore batch-size- and arch-dependent; the 1024-group tree is a **C-mode choice**, not SGLang parity.

### Shape facts [S HF-B config, M header]
- 24 physical layers; L6..L17 looped T=3 → 48 visits.
- H=2304; 24 q heads, 8 KV heads, head dim 128.
- Global layers {5,11,17,23}; others SWA window 1024 (exactly 1024 keys including self; §7.6 records SGLang's DSPARK difference).
- **No RoPE.** Position enters only via the relative bias for δ<1024, the causal short convs, and global τ_t = 1 + 0.1·ln max((pos+1)/8192, 1) [S refmath L9].
- MoE: 128 experts, top-8, sigmoid + bias, renormalised ×8, softcaps 4 (gate) and 25 (up); |act| ≤ 4·25·route_scale [S inkling2_moe.py:404-405]. NVFP4 L0–19, MXFP8 L20–23.
- Final logits 30·tanh(z/30), vocab ≥ 200058 masked.
- No MTP/DSpark head in Base [S HF-B].

### Residual structure [S AR, M, LP, LK]
**State** (𝔅, P): list of stored bf16 blocks plus a bf16 running partial. Boundary when ℓ mod 6 = 0 (ℓ ∈ {0,6,12,18}): append P to 𝔅, then P ← bf(A+F). Otherwise P ← bf(P+A+F).

**AttnRes.** AR(S; q) = Σ_n π_n r_n S_n, r_n = rsqrt(mean S_n² + 1e-6), π = softmax_n(⟨S_n, q⟩·H^-½·r_n) in fp32.

**Readers.** 56 depth-wise readers [S GF; AR:56-62]: local attention input 1 query each; global attention input 3 (Q, K, V); MoE input 1 per layer; output 1.

**MoE read:** non-boundary AR over 𝔅 ∪ [P + A] (A unrounded fp32 addend on last source, shares r_P); boundary (L0, L6, L12, L18) AR over 𝔅 ++ [P, A] with own r_A [S refmath L20; AR:133-158].

**Loop.** Prelude once. Each pass restarts from (𝔅=[x0], P=B1). For p ≥ 1, bank (B2^(p−1), B3^(p−1)); stream λ ∈ {Q,K,V,MoE} reads m_λ = AR(bank; row λ of cross-pass queries). Controller per stream: h = bf(down·[bf(rms d); bf(rms m)]) (C-mode: 4×1024+512 K groups summed in order); x′ = (1 − tanh(F h))⊙d + tanh(G h)⊙m [S LK:137-183]. Local layers at p ≥ 1 fan one depth-wise x out into **three** streams, each with own message and controller, normalised with the shared attn_norm [S M:122-133]. Coda once on pass-(T−1) state.

**Per-visit state.** Own KV slot and 4 conv states (k, v, attn, mlp). Slot = ℓ if p = 0, else 24 + 12(p−1) + (ℓ−6) [S CFG:194-209]. Messages and (𝔅, P) are per-token, recomputed, **not** stored in KV (matters for H5, §5.2).

### Numeric modes (recorded in every manifest)

| Mode | Weights | Activations, transcendentals | Where implemented | Use |
|---|---|---|---|---|
| **X** | dequantised exactly | fp32/fp64, no bf16 rounding | Python golden/ref (torch/numpy, Accelerate-backed per P9b) | drift reference; theorems over ℝ |
| **X32** | same | fp32 storage at all refmath bf16 points | Metal debug plan + Python X | FD-JVP, smooth lenses (§8.7) |
| **C (canonical, default)** | NVFP4/MXFP8 code×scale exact in half/bf16 (Q1/Q2) | bf16 at refmath rounding points; f32 accumulation over cspec trees; exact rsqrt; cspec polynomial transcendentals (D1) | cspec → shared header → Metal and **ix-cemu** (bitwise golden) | all research and generation |
| **S (SGLang-quant)** | same | refmath Q2/Q5/X2 activation quantisation matching the **pinned CUDA-day backend** (static per-expert act_scale for mega-MoE L2, or dynamic "fouroversix" per-row on routed paths, per manifest) | Python golden/ref profile S; engine variant later (E14) | CUDA anchor; W4A4 parity |
| **FAST** | int8/4-bit trunk and head, fp8 global KV past L*, fast math per kernel | — | Metal | generation only; KL+eval-gated (§7.5) |

C-mode deliberately differs from SGLang (SGLang uses .approx rsqrt in decode, different double rounding in prefill vs decode, arch-dependent trees [S refmath §8; inkling2_linear.py:234-250]). Whether training matched X, C or S is unknown [S refmath §9].

### cspec: the C-mode op catalogue (new, M1b)
One TOML/JSON file (golden/cspec/ops.toml) listing per op: inputs/outputs dtypes, every rounding point, reduction tree (K-group width and order, 256-key chunking, slot order), fma placement, FTZ assumption (from NP1), and polynomial coefficients + range reduction for exp/tanh/sigmoid/log/rsqrt-refinement (ln(1)=0 and tanh(0)=0 exactly). A generator emits:
- cspec.h (MSL-compatible C subset, shared by MSL kernels and a C shim) and cspec.rs (consumed by ix-cemu);
- later (M9) an ITL import, so ITL's Bits instance is checked against ix-cemu, not vice versa.

### Unknowns M1 must settle (CUDA dump + checkpoint scans)
NVFP4 nibble order; whether MXFP8 scales repeat across 32 rows; conv-state dtype; DSpark rnn_hidden form (spec decode only); BOS handling for Base; whether any pass index enters attention (A4); FA backend window convention in normal vs DSPARK mode.

---

## 3. Architecture

~~~
researcher: Python notebook / CLI
   |  inkling.trace(...) builds an intervention TERM in HookIR (canonical s-expr + hash); no callbacks in compiled plans
   v
ix-py (PyO3) ---- ix-serve (optional local RPC) ---- ix-jobs (sharded, resumable; disk-ledger checked)
   |
   v
ix-plan: (term, L_in, L_out est, B<=8, L_ctx, T, capture budget, thermal, display, mode) -> Plan{plan_id}
   |       uses ix-core-scalar (Profile v1: visit/slot/ring arithmetic, bit-unpack)  <- Lean model + Anneal receipts
   |       uses ix-core-v2 (allocator, safetensors validate, capture offsets)       <- Anneal v2 or Verus/Kani
   v
ix-model: visit graph (12+12T visits), site table, plan table (emitted by Lean: lake exe emit-plan;
          diffed against Spec.Model structure export and against golden/ visit graph)
   |
   v
ix-kernels: one .metallib + MTLBinaryArchive
   ^  kernels/*.metal (handwritten, #include cspec.h; authoritative until a generated twin is bit-equal and >= as fast)
   ^  generated/*.metal + *.vc.lean + *.meta.json  <- ITL (M9+)
   v
ix-metal: objc2-metal, MTL4 queue if bindings allow (else Metal 3), residency set + heartbeat,
          precoded token graphs, GPU sampling, typestate buffer lifetimes, command-buffer duration caps (P19)
   |
ix-weights: safetensors -> validate (ix-core-v2) -> 16KB-aligned pack + per-tensor sha256 + dequant views
ix-trace:   capture rings -> writer thread (pwrite, F_NOCACHE) -> run store; GPU reducers; replay log
ix-cemu:    Rust CPU emulator of C-mode (cspec.rs; explicit loops, f32::mul_add, fixed trees, rayon) = L2/L3 bitwise golden
   v
M4 Max GPU (40 cores, 64 GB unified)

off the hot path:
  golden/  ref/inkling2_ref.py (layer-streamed; profiles X, X32, S)   cspec/ (ops.toml + generators)
           cuda_day/ (patched SGLang dump harness, manifest)   mlx_scope/ (M0.5 provisional microscope)
  lean/spec    (leanprover/lean4:v4.37.0; Mathlib rev b19a33db = tag v4.37.0, taken from FloatLib's manifest; FloatLib pinned)
  lean/anneal  (Anneal's own toolchain per trusted/lean/lean-toolchain, no Mathlib)  ix-core-scalar specs/proofs
  bench/ probe/  machine.json history, tune.db, tuned.lock
~~~

**Rules:**
- Hot path = Metal kernels + the ix-metal token graph. Lean, Anneal, golden, ix-cemu and the capture writer never sit on it; capture writer on an E-core thread in debug plans only.
- The 48-visit structure is data emitted from Lean and diffed against two independent sources (§5.4 L0b). Rust never re-derives model structure.
- Debug features are different plans, never runtime branches (§8.3).

---

## 4. The tile DSL ("ITL")

### 4.1 Staging
- ITL is **not** an oracle for M3. The M3 oracle is ix-cemu built from cspec (§2). ITL arrives in M9 and is checked against ix-cemu.
- **S0 (M9).** ITL generates index/layout/schedule skeletons and integer VCs for kernels whose bodies stay handwritten (cuda-oxide pattern [S leangpu §1.1]).
- **S1 (M9).** Three full families: expert GEMV/GEMM × {nvfp4, mxfp8} × M-twins; dense GEMV × {bf16, i8} × M-twins; chunk-partial attention × {local, global}. A generated kernel replaces handwritten only if bit-equal and at least as fast.
- **Kill rule.** If S1 kernels are > 15% slower than handwritten six weeks into M9, freeze ITL at S0, record in ASSUMPTIONS.md.

### 4.2 L1, algebra IR
~~~
dtype ::= f32 | f16 | bf16 | e4m3 | e2m1 | ue8m0 | u8 | i32
Expr  ::= input | const
        | map ScalarFn e*        -- + - * fma max min exp tanh sigmoid rsqrt log softcap(c) clipS(θ) round(dtype)
        | reduce Monoid ax RTree e
        | contract axes accDtype RTree e e
        | fold StateMonoid ax RTree e       -- chunk-partial online softmax incl. sink partial; depth softmax
        | gather idx e | segsum idx e       -- MoE combine in slot order; no scatter-add, no float atomics
        | topk k tiebreak e                 -- ties -> lower index
        | dequant BlockFmt codes scales outer
        | conv1d_causal taps idxConv e state  -- idxConv ∈ {static_last_is_current, dynamic_row0_is_current}
        | reshape | transpose | slice | concat
        | tap SiteId e | subst SiteId Expr e
~~~
- round(dtype) explicit, so double rounding is visible (ClipS with τ; NVFP4 w13 on SM120 [S refmath L10, Q3]).
- Three-stream fan-out explicit: packed projection = contract over three row-blocks, each with its own input vector (§6.2).
- tap/subst in ITL refine HookIR's tap/subst (§5.2 H1–H3 are first proved over HookIR in M4, re-proved for ITL in M9).

### 4.3 L2, schedule IR
grid → threadgroup → simdgroup(32) → lane; tile_loop, stage, phase/barrier, simd_reduce (fixed butterfly), mma8x8 (opaque). Index maps affine or GF(2)-linear → omega / bv_decide. Templates parametric in (TM, TN, TK, SG, SPLIT); autotuner instantiates only templates whose per-element RTree is fixed by (reduction length, static config).

### 4.4 Semantics: one denotation, four scalar instances
1. **ℝ (Mathlib).** Spec channel.
2. **Rnd u.** (x∘y)(1+δ), |δ| ≤ u_op; transcendentals k_op·u; FTZ flag from NP1; overflow side condition.
3. **Bits** (FloatLib F32/F16/BF16, FTZ-parameterised). Executable; checked against ix-cemu on small shapes (ix-cemu is the realistic-size golden; Lean Bits is too slow for full tensors).
4. **Abstract deterministic F.** A typeclass whose laws are *fields* (hypotheses), never Lean axioms. Laws restricted to what IEEE RNE actually satisfies: fsub a a = +0 for finite a; fadd x (+0) = x for x ≠ −0 and x not NaN. The Bits instance must *prove* these laws from FloatLib, which keeps the development consistent.

mma8x8 is uninterpreted in instances 3–4; in instance 2 it carries the A-MMA envelope. #print_axioms audit in CI: only Lean's standard axioms allowed.

### 4.5 Codegen and compile
- **Printer.** Tile.EmitMSL total printer (~1.5k LOC [E]) to an MSL subset (explicit casts, explicit fma(), no templates). Tile.ParseMSL with parse ∘ print = some (K3).
- **Compile mode.** Fast math off (MTLCompileOptions math mode safe). Whether safe mode prevents implicit a·b+c contraction is unverified: P17c checks bits against fma(a,b,c) and against separate rounding. If contraction occurs: #pragma METAL fp contract(off) if it exists (unverified; check the MSL spec PDF), else a volatile/as_type barrier idiom with measured cost.
- **Transcendentals.** cspec polynomials (D1) from day one in handwritten kernels via cspec.h; ITL emits the same sequences in M9.
- **Outputs.** Each kernel (handwritten via a sidecar, generated via ITL) emits .meta.json (bytes, FLOPs, RTree hash, buffers, threadgroup size).
- **Toolchain.** lean/spec: leanprover/lean4:v4.37.0, Mathlib rev b19a33db3379b26e9dd8e640ee93c4f0548fca0a (tag v4.37.0), exactly as FloatLib's lake-manifest.json pins [M gh api today]. Lake allows one mathlib per workspace, so Mathlib v4.37.1 (different commit) is excluded. TorchLean is added only if its manifest resolves to the same mathlib rev (checked in M0); else dropped.

---

## 5. Verification plan

### 5.1 Proof boundary

| Layer | Treatment |
|---|---|
| Proved in Lean | model algebra over ℝ; exact-ℝ decomposition identity; pass isolation; index/slot/ring math; dequant exactness; hook laws over HookIR; dependency cone; chunk-partial online softmax; planner budget; integer kernel VCs |
| Bounds + runtime certificates | B4a crude residual bound (Tier 1); per-op Rnd bounds (Tier 2); routing margins; clip margins; measured s_ρ distributions |
| Tested bitwise | Metal kernels vs ix-cemu; engine end-to-end vs ix-cemu |
| Tested by tolerance | ix-cemu vs Python X (drift band); Python S vs CUDA dumps (anchor); printer beyond round-trip; Apple compiler/driver; mma8x8; FFI; mmap; tokenizer |
| Anneal | ix-core-scalar (Profile v1) and, experimentally, ix-core-v2 (Profile v2) on x86_64-linux |

### 5.2 Theorems, by tier
Cut from the bottom under pressure: Tier 3 first, then Tier 2. Tier 0 is never dropped, but its Lean *timing* is timeboxed (M2 rule below).

**M2 Lean timebox.** M2 proves only S1, S2, S3, D1 and the exact-ℝ parts of D2/D3. If S1 + D1 are not sorry-free by end of week 11, freeze Lean at the index lemmas, record in ASSUMPTIONS.md, and continue research without Lean gating it.

#### Tier 0: research-bearing, must have (M2 → M4)

**D1 attnres_linear (M2).** For any S_n with r_n > 0, AR(S; q) = Σ_n c_n S_n, c_n = π_n r_n, Σπ_n = 1.

**D2 block_sum_exact (M2, ℝ part).** Over ℝ with the engine's actual stored operands, every stored block B_i = Σ_{w∈block i} o_w + Σ_{k∈block i} ρ_k, where ρ_k := bf(P+A+F) − (P+A+F) is the rounding residual of one partial update; boundary rule included. This is an identity by definition of ρ; its research value comes from measuring ρ (L4) and bounding it (B4a).

**D3 mlp_read_cases (M2, ℝ part).** Non-boundary: addend A shares r_P. Boundary L0/L6/L12/L18: A is a separate source with own r_A.

**D4 goodfire_decomp (M4).** For every reader stream s at every visit (incl. per-stream fan-out at p ≥ 1), x′_s = Σ_w c_w + c_ρ with current-pass c_w = κ⊙α_{i(w)} r_{i(w)} o_w, previous-pass c_w = γ⊙β_{i(w)} r^[p−1]_{i(w)} o_w, and c_ρ collecting D2 residuals routed through the same coefficients plus AR and controller cast residuals. If x′_s ≠ 0, Σ_w s_w + s_ρ = 1, s = ⟨c, x′⟩/‖x′‖². **Honest statement:** this is the exact-ℝ identity; c_ρ is defined to close it. The claim "the rounding share is small" is **measured** (every F4 figure reports the |s_ρ| distribution) and bounded by B4a, not by D4.

**D5 pass_isolation (any T ≥ 1, M4).** State entering pass p's first layer = prelude output; pass p depends on earlier passes only through bank(p−1) and the pass-p KV/conv slots of earlier tokens; never bank(p−2).

**D6 ranges (M4), restated.**
- Over ℝ: Σπ = 1; κ = 1 − tanh(·) ∈ (0,2); γ = tanh(·) ∈ (−1,1); ‖k̂‖ ≤ θ_qk (no τ on k); ‖q̂‖ ≤ θ_qk·τ_t and ‖r̂‖ ≤ θ_rel·τ_t on global layers (τ applied after clip, refmath L10/L13), ≤ θ without τ on local layers; per-head ‖v̂‖² ≤ 128 (value norm without gamma; strict bound depends on eps, state ≤); |30·tanh(z/30)| < 30; |act| ≤ 4·25·route_scale = 800 [S inkling2_moe.py:404-405]; τ ≥ 1, τ ≤ 1 + 0.1·ln(64) ≈ 1.42 at 512K.
- Float corollary: each bound holds with a 1-ulp (bf16) slack; float tanh may return exactly ±1, so κ ∈ [0,2], γ ∈ [−1,1].
- L4 runtime checks use the closed float intervals with bf16 slack.
- C3 (fp16 KV) needs only k̂ and v̂ bounds, which are τ-free, so it still holds.

**S1 visit_bijection, cache_slot_bijection (M2).** For every T, (ℓ, p) ↦ visit and ↦ slot are bijections onto Fin(12+12T); agree with [S CFG:194-209] at T=3. decide for T ≤ 8, omega in general.

**S2 ring_sizing (M2), parametric.** For chunk C ≥ 1, speculative depth k_max ≥ 0, write-chunk-then-attend schedule, define R_min(C, k_max) and prove: (a) any R ≥ R_min gives every query i exactly positions [max(0, i−1023), i] with correct contents; (b) tightness: R_min − 1 admits a counterexample. Candidate R_min = 1023 + C + k_max (live positions at chunk start s are s−1023 .. s+C−1, plus k_max retained for rollback); Lean settles the exact form. Corollary: C = 1, k_max = 0 ⇒ R = 1024 is correct (plain decode). The Strata ring-overwrite bug [SR tune] is the counterexample for C > 1 at R = 1024.

**S3 chunked_conv_eq (M2).** Chunked sconv with 3-row carried state equals unchunked causal conv, both index conventions (static: last tap = current; static_w row 0 = current) [S refmath L7/L8].

**Q1 nvfp4_blockprod_exact (Lean in M4; M1 gate is an exhaustive Rust/Python table check).** For every E2M1 code c and finite E4M3 scale s, e2m1(c)·e4m3(s) is exact in fp16 and bf16 (≤ 6 significant bits, in [2^-10, 2688] ∪ {0}). The per-expert amax/2688 factor is not exact (2688 = 2^7·21), applied once in fp32 in the epilogue; a ledgered C-mode rounding point.

**Q2 mxfp8_exact_given_range (Lean in M4; M1 gate is the scan).** x·2^(e−127) exact in f32 when normal; exact in fp16 iff e ∈ R16. Checkpoint scan certificate lists layers satisfying R16 and whether scales repeat across 32 rows.

**H1 tap_transparent, H2 erase, H3 subst_id (M4, over HookIR; re-proved for ITL in M9).** HookIR = the site table + the term language of §8.2, as a Lean inductive with a denotation parametric in the abstract F instance (§4.4).
- H1: inserting taps leaves non-tap outputs unchanged.
- H2: erase(H(P)) = P syntactically; CI checks dispatch lists and PSO hashes.
- H3: subst s ← s is the identity. SAE delta splice s + (D(clamp E s) − D(E s)) equals s **up to the sign of zero** when nothing is clamped and D(E s) is finite. Engine policy: splice sites canonicalise −0 → +0 (stated in the manifest) and the splice kernel guards Inf/NaN (falls back to s and flags the site). The F-laws used are typeclass hypotheses restricted to finite / non-−0 inputs, proved in the Bits instance.

**H4 dependency_cone (M4).** A change at (pos t, visit v) cannot affect any site at pos < t or at (pos t, visit < v).

**H5 cone_patch_correct (M7).** Recomputing only the H4 cone from a forked clean prefix **plus a stored per-(pos, visit) state snapshot of (𝔅, P, bank)** equals a full re-run. Without the snapshot, positions t′ > t must recompute visits < v. Snapshot cost ≈ 5 × 2304 × 2 B ≈ 23 KB per (visit, token) [E], charged in the cost model and PL1.

#### Tier 1: speed-by-proof and determinism (M5–M9)

**A1 chunk_partial_softmax_with_sink.** Canonical attention (prefill and decode identical): keys partitioned into **absolute-index-aligned 256-key chunks** (first and last chunks partial; for SWA the window [i−1023, i] intersected with these chunks); each chunk computes a local (m, l, acc) partial; a sink partial (z, 1, 0) seeds a **left fold** in chunk order. Theorem: the fold equals softmax over keys ∪ {sink: logit z, value 0}, times V, and equals o ⊙ σ(lse − z) [S refmath L17]. Running-max flash attention is not the canonical form and is not used in C-mode. Instantiated for local SWA + relative bias, global + τ, depth AttnRes, head logsumexp.

**A2 rel_bias_window.** Bias applies iff 0 ≤ i−j < 1024.

**B4a decomp_residual_crude_bound (promoted from Tier 2).** For the AR + bf16 partial-update path only: ‖c_ρ^{partial}‖ ≤ γ_n(u_bf16)·Σ‖c_w‖ with a standard γ_n = n·u/(1−n·u) bound. Turns the L4 |s_ρ| check into a stated bound for that component; controller and cast residuals stay measured until B4 (Tier 2).

**R1 reduce_order_irrel, split_k_eq** over commutative monoids.

**R2 schedule_and_batch_invariance.** In F semantics, two schedules with the same per-element reduction tree give bitwise-equal outputs given race freedom (K1), A-SIMD (simd_sum order deterministic at width 32) and A-MMA (mma8x8 row r depends only on row r of A; P18). Corollaries: batch composition (B ≤ 8), occupancy-chosen chunk grouping and plan switches are bit-neutral; prefill = decode iff both use the same per-element trees (§8.4).

**R3 tau_elide (Bits instance).** pos+1 ≤ 8192 ⇒ max(·,1) = 1 exactly, cspec log gives ln(1) = 0 exactly, τ = 1, bf(bf(y)·1) = bf(y).

**K1 per-kernel integer VCs** (generated; build fails on open goal). **K2 fusion_preserves_rounding.** **K3 printer_roundtrip.**

**RT1 routing_margin.** sel₍₈₎ − sel₍₉₎ > 2ε_sel ⇒ float top-8 = exact top-8; margin emitted as a debug tensor.

**C3 bf16_to_fp16.** Exact for |x| ∈ [2^-14, 65504] ∪ {0}; with D6 (k̂, v̂), fp16 KV never overflows. Not extended to bf16 activations into simdgroup_half8x8 (D3).

**PL1 plan_total_fits.** plan(·) total; KV(T) + rings(C, k_max, T) + scratch + capture + snapshots + weights ≤ RAM budget; and SSD ledger (captures, snapshots, packs) ≤ disk quota. KV and slot counts are functions of T (global visits 2+2T, local 10+10T). PL1 also constrains the **test grid** (§5.4 L1).

#### Tier 2 (M9–M10)
- **B4 decomp_float_residual (full, Rnd).** All residual components.
- Rnd bounds for GEMV at a fixed tree, RMSN, chunk-partial softmax, softcap.
- **K4 template_refines (L2 ≡ L1)** for the three S1 families.
- **D7 dla_linear.** With α, β, κ, γ, all r, final-norm rstd frozen, pre-softcap logits are affine in {o_w, ρ}.
- **D8 sconv_tap_split.** Static convs: o_w = 4 token-tap components + rounding; dynamic k/v convs on globals: same with per-token taps frozen.
- **D9 head_split (new).** gate⊙σ acts elementwise before wo, so pre-sconv attention output = Σ_{h<24} wo[:, h-block]·(g⊙a)_h exactly over ℝ; with D8 static attn_sconv, o_attn = Σ_h Σ_tap o_attn.heads[h].tap[j] + rounding. Elementwise-ness of gate_attn checked against ATT before stating.
- **A4 no_pass_index, A5 general_T** (after full ATT read).
- Host: F3 alloc invariants; capture_offsets; restore_replay; E2/F4 rollback after accepting j of k drafts.

#### Tier 3
SD1–SD4 spec-decode losslessness; megakernel liveness; PL2 no-flap; Q4 int8 requant bound.

### 5.3 Anneal
**What it can do today** (694bbfac, Stage 0 alpha [S docs/alpha.md:9-25]): Profile v1 = scalar integer code, refuses place projections (fields, indexing, deref) [S alpha.md:210]; Profile v2 adds slices/refs, no aliasing model, no locked correspondence [S PROFILE_CARD]; floats refused (alpha.md:209); zero dependencies required (alpha.md:33-35); target x86_64-unknown-linux-gnu only (rustc-capture/src/lib.rs:723-725); Linux-only sandbox, Nix setup. Selecting --panic abort selects v2 (per red-team reading of alpha.md:132; re-verify in spike).

**Split crates:**
- **ix-core-scalar** (Profile v1 target): visit_of(ℓ,p,T), cache_slot(ℓ,p), ring index/size arithmetic, NVFP4 nibble extract, E4M3/E8M0 bit-unpack to code indices — all pure u32/u64 functions, no indexing, no structs, no panics.
- **ix-core-v2** (Profile v2, experimental): page allocator (F3), safetensors validate, capture offsets, planner fixed-point budget. Receipts labelled "v2, no locked correspondence".

**Spike (M1, 3–5 days, weeks 3–4).** Lima/UTM x86_64 VM locally (decision D7) or small cloud VM; install Nix + Anneal; receipt visit_of and cache_slot against Lean specs. Also test whether a #![no_std] crate using alloc::vec::Vec passes Anneal's no-dependency capture (undocumented). Records VM speed, setup cost, receipt workflow. **Kill:** if no receipt in 5 working days, Anneal drops to "nice-to-have" and ix-core-v2 goes to Verus/Kani in M10; ix-core-scalar is then covered by exhaustive aarch64 checks against Lean #eval only.

**Assurance gap.** Receipts are for x86_64; the shipped binary is aarch64-darwin. Close by exhaustive aarch64 checks of every ix-core-scalar function against Lean #eval: Fin(12+12T) visits for T ≤ 8, ring positions mod R_min(C,k) for every plan-grid C, all 256 byte codes.

**Fallbacks:** Verus (allocator, slot map), Kani (header parser). Kill rule R5.

### 5.4 What is tested: the differential ladder

**L0 structural.** erase(plan_debug) == plan_prod on dispatch lists and PSO hashes; production PSO set unchanged when hook code changes.

**L0b spec↔implementation link (M4).** Lean exports Spec.Model's per-site structure as data (sources per reader, coefficient formulas, boundary flags, stream fan-out, slot map) via lake exe emit-structure; CI diffs it against (a) the ix-model visit graph and (b) a structure dump from golden/ref. Optional (M6+): run Lean Spec.Model in Float64 at full size, layer-streamed via the C shim, on 2 real tokens and compare every site against CUDA dumps ("the spec is validated", distinct from "the theorem is proved").

**L1 self-bitwise.** Grid constrained by PL1 (at ~48 GB wired budget, §7.1): L ∈ {1, 1K, 8K} × B ∈ {1, 4, 8}; L = 64K only at B ≤ 4 (≈ 8.6 GB global KV at B=4 [E]). SHA-256 of logits, KV and conv state equal across hooks off / taps on all sites / identity-subst on all sites; 1000 identical reruns; forced re-plans at every bucket boundary; prefill- vs decode-captured (gated by P18).
- Pre-commit: ~20 prompts, L ≤ 8K, B ∈ {1, 4}.
- Nightly: ~200 prompts, full PL1-constrained grid.

**L2 per kernel.** GPU result == ix-cemu bitwise for every non-mma kernel on random and adversarial inputs: clip thresholds 22.63 and 8.0, softcap saturation, router ties, denormals (FTZ), ±0, NaN/Inf. mma kernels within the A-MMA envelope. From M9: ITL Bits == ix-cemu on small shapes.

**L3 golden, per visit.** ix-cemu (C, bitwise to engine) vs Python X: teacher-forced local error per visit, free-running drift, routing-aware diff (on a top-8 flip, rerun with subst topk_ids ← ref; report flip rate per visit), KL and top-1 — this *defines* the C-vs-X band (G1). Python S vs CUDA dumps: per-site tolerances. FineWeb PPL ≈ 7.6 [SR llama.cpp #32695] is a smoke test only.

**L4 online invariants (debug plans).** Σα = 1 (± fp32 slack); κ ∈ [0,2], γ ∈ [−1,1] closed with bf16 slack; |act| ≤ 800; norm bounds per D6 float corollary; |s_ρ^{partial}| ≤ B4a, other s_ρ components ≤ measured p99.9; NaN sentinels; routing margin.

**L5 capability evals (new).** Pinned log-likelihood harness run through the engine (and through Python X in M2): HellaSwag, ARC-e/c, LAMBADA, PIQA, few-shot GSM8K (base-model prompting), code PPL. Dataset revisions and prompt templates pinned in interp/evals/. Used in M2 (reference baseline), M4 (engine), the FAST gate (§7.5), E1 (accuracy per T) and E11. External anchor: on a varloop checkpoint SGLang reports gsm8k 84.0% at 1 pass vs 88.5% at 3 [S mdx:89] (instruct-side, different checkpoint; qualitative comparison only).

**Tokenizer parity.** Rust tokenizers on tokenizer.json == HF tokenizers == tiktoken model on 10K FineWeb docs + special tokens; BOS behaviour pinned in M0.

### 5.5 TCB and assumption ledger (TRUST.md, ASSUMPTIONS.md)

**TCB:** Lean kernel; FloatLib definitions; MSL printer (narrowed by K3); Apple Metal compiler and driver (keyed per OS build, §8.4); mma8x8 rounding; Rust unsafe FFI and mmap; cspec generator (emits both cspec.h and cspec.rs from one source); ix-cemu (cross-checked against Python X within band and, from M9, against ITL Bits); Python reference (anchored by CUDA dumps); C shim for Lean Float64 runs.

**Ledgered assumptions** (a failed probe fails the C-mode build; none is a Lean axiom):

| ID | Assumption | Probe |
|---|---|---|
| A-FTZ | GPU fp32/fp16 denormal behaviour | NP1 |
| A-SIMD | simd_sum determinism | NP2 |
| A-ULP | precise:: ULP (only if D1 picks intrinsics) | NP3 |
| A-RNE | bf16 conversion RNE | NP4 |
| A-CONTRACT | no implicit fma contraction | P17c |
| A-MMA | mma8x8 row independence and determinism | P18 |
| A-NIBBLE | NVFP4 nibble order | CUDA dump + header scan |
| A-PRINTER | printer correctness beyond K3 | — |
| A-F | F-typeclass laws (restricted forms, §4.4) | proved in Bits instance; hypotheses elsewhere |
| A-OS | compiler/driver unchanged within a contract key | boot-time golden-stream fingerprint (§8.4) |

---

## 6. Kernels per op on the M4 Max, with rooflines

**Platform facts:**
- No GPU neural accelerators on M4: llama.cpp enables its tensor API only for MTLGPUFamilyApple10 [S ggml-metal-device.m ~1130]; MLX gates NAX on gen ≥ 17 [S mlx device.cpp:1153-1170]. All GEMM = simdgroup_matrix 8×8.
- Bandwidth 546 GB/s [S Apple spec]; ~480 GB/s achievable [E, P1].
- FP16 peak ~16 TFLOPS [E; clock unknown].
- Barrier cost 5.6 µs/group on M3 Max [SR tune]; M4 unknown (P7).
- CPU has SME/AMX reachable through Accelerate [E, P9b measures]; used for the Python X reference, not the hot path.

### 6.1 Decode byte budget per token (header-parsed [M], times [E] at 480 GB/s)

| Item | Per visit | Per token | Notes |
|---|---|---|---|
| Dense, local core visit with controllers | 59.1 MB | — | wq 14.16 + gate_attn 14.16 + wo 14.16 + wk 4.72 + wv 4.72 + wr 1.77 + router 0.59 + 4 controllers × 1.18 [M hdr] |
| Dense, visits without controllers | 54.4 MB | — | prelude, coda, pass-0 core |
| Dense total | — | ≈ 2.72 GB | 24 × 54.4 + 24 × 59.1 [M-derived] |
| Experts NVFP4 top-8 | 35.8 MB | 44 visits → 1.58 GB | 4.48 MB/expert [M hdr] |
| Experts MXFP8 top-8 | 65.7 MB | 4 visits → 0.26 GB | total 1.84 GB, matches Strata [SR] |
| Unembed BF16 | — | 0.92 GB | 200,058 real rows |
| Local rings past 1K ctx | 4 MB | 40 visits → 0.16 GB | (10+10T) visits in general |
| Global KV | 4 KB × L | 32 KB × L | (2+2T) global visits × 8 heads × 128 × 2 × 2 B [M-derived] |

| Trunk | Bytes/token short ctx | BW floor | + 365 groups × 5 µs [E] | Tok/s [E] |
|---|---|---|---|---|
| C-mode BF16 | 5.64 GB | 11.8 ms | 13.6 ms | ~74 |
| FAST int8 trunk + head | 3.82 GB | 8.0 ms | 9.8 ms | ~102 |
| FAST 4-bit (gated) | ~3.0 GB | 6.3 ms | 8.1 ms | ~123 |

- Crossover global KV = weights: L* ≈ 175K (BF16), ≈ 120K (int8) [E]. The brief's "1.7–2 GB/token, crossover ~60K" counted experts only and is wrong for this checkpoint.
- At 128K: +4.2 GB/token → ~22 ms C-mode (~45 tok/s), ~17 ms FAST (~58 tok/s) [E].
- These are inputs to the G4 formula; the real targets wait for P1/P7.

### 6.2 Three-stream fan-out

| Rows | Input |
|---|---|
| wq, wr, gate_attn, attn_sink_proj | ξ_q |
| wk (+ k weight_proj) | ξ_k |
| wv (+ v weight_proj) | ξ_v |

Pass 0 local: ξ_q = ξ_k = ξ_v. Global layers and local layers at p ≥ 1: three distinct normalised vectors. Packed [8,600 × 2304] (3072+3072+1024+1024+384+24 rows) is read once, each row-block with its own input vector; weight bytes unchanged. Extra cost: 3 RMSNorms, 3–4 controllers, 3 input vectors in threadgroup memory. Cost model charges controllers 4 × 1.18 MB + one extra barrier (down→up) on p ≥ 1 visits.

### 6.3 Decode chain per visit (M = 1, twins M = 2..8 on the same RTrees)

~~~
G1 attnres_in   : finish depth-mix for attn readers (scores prefetched by previous G7 epilogue); if p>=1: message AR
                  over bank for 3 streams + controller DOWN (4608->64, cspec tree 4x1024+512 in order)  [one dispatch]
G2 qkvrgz       : prologue: controller UP+blend (p>=1), RMSN per stream; body: packed GEMV 8600x2304 (+weight_proj)
                  epilogue: k/v sconv (static|dynamic) + state shift, q/k/rel ClipS, tau (pos+1>8192 only; R3),
                  v head-RMS, KV write (ring|page)
G3 attn_partials: per (kv-group, absolute-aligned 256-key chunk) local (m,l,acc) partial, rel-bias in-kernel
G4 attn_out     : sink-seeded left-fold of chunk partials in chunk order, sigma(g)*sigma(lse-z), wo GEMV, attn_sconv;
                  epilogue: dot(A, mlp_query_l) and RMS partials for G5
G5 moe_in       : MoE depth-mix (non-boundary addend | boundary separate source), controller (p>=1; G5a/G5b split),
                  mlp_norm, router GEMV, sigmoid+bias top-8 (ties lower id), renorm x8
G6 w13          : 8 experts x 2304 interleaved rows, NVFP4/MXFP8 decode (code x scale exact in half, Q1),
                  amax/2688 and gamma_k in epilogue, softcapped SwiGLU
G7 w2_epi       : 8 x [2304x1152] GEMV, slot-order sum, mlp_sconv, partial/block update;
                  epilogue: AttnRes score partials of the new source for every future reader
~~~

**Budget [E]:** 7 groups × 24 visits (p = 0 or outside core) + 8–9 × 24 (p ≥ 1) + head/sampling 3 ≈ 360–390 groups/token, vs Strata's measured 651 [SR]. Stretch ≤ 250: redundant G1 depth-mix in G2's prologue (≤ 5 × 2304 fp32 per threadgroup; SLC-resident only if P3 confirms), router logits as a split-K side output of G4. Megakernel §6.6.

### 6.4 Kernels per op ([E] at 480 GB/s, 10 TFLOPS effective, short ctx)

| Op | Decode kernel | Bytes/visit | Decode time | Prefill kernel | Notes |
|---|---|---|---|---|---|
| embed + embed_norm | embed_gather_norm | 4.6 KB | latency | same, rows | fused with first AttnRes init |
| Depth AttnRes (56 readers) | inside G1/G5/G7, out_mix | ≤ 23 KB src + 9 KB q | latency | attnres_rows | Strata: per-(state, query) split +4.6%, early scoring +2.7% [SR] |
| Messages + controllers (p ≥ 1) | G1/G2/G5 | 4.7 MB | ~10 µs | ctrl_rows | Controllers and router gate.weight are BF16 in the header [M]; attn_res queries, cross-pass queries and gate.bias are F32 and **stay F32** (~0.5 MB total) |
| Packed q/k/v/r/gate/sink | G2 | 39.6 MB BF16 / 19.8 MB int8 | 83 / 41 µs | gemm_sgm 64×64 | one simdgroup per row (Strata +0.9% [SR]) |
| k/v sconv, clips, τ, v-norm, KV write | G2 epilogue | small | — | sconv_chunk (halo 3) + clip | ring = R_min(C, k_max) (S2) |
| Local attention (40 visits) | G3/G4 | 4 MB | 8.5 µs | attn_prefill_local, chunk-partial form | rel bias every key in window |
| Global attention (8 visits) | G3/G4 | 4 KB·L | 8.5 µs @1K; 0.27 ms @32K; 1.09 ms @128K | attn_prefill_global, chunk-partial form | chunk grouping across threadgroups is bit-neutral (left fold fixed) |
| wo + gate + attn_sconv | G4 | 14.2 MB | 30 µs | gemm | |
| Router | G5 | 0.59 MB | 1.2 µs | gemm + topk_rows | margin as debug tensor |
| Experts NVFP4 | G6/G7 | 35.8 MB | 75 µs | moe_permute (stable integer sort by (expert, token)) + moe_grouped_nvfp4 (64-wide K-slice dequant to threadgroup, E4M3 256-entry table) + moe_unpermute_sum (slot order) | don't micro-tune decode dequant: Strata −10% [SR] |
| Experts MXFP8 (4 visits) | G6/G7 | 65.7 MB | 137 µs | same | |
| Head | final_mix_norm_unembed + sample_fused | 0.92 GB / 0.46 GB int8 | 1.9 / 0.96 ms | same | logits never written in production |
| Sampling | sample_fused: softcap → mask ≥ 200058 → T → top-k/p → Philox(seed, seq, pos) → token buffer → next embed_gather | — | — | — | CPU checks EOS 199999 and stop strings one token behind |

**Prefill [E].** ~9.6 GFLOP/token (2 × (27.2M dense + 63.7M expert) × 48 + 2 × 0.46B head); ≈ 1.0–1.1k tok/s at 10 TFLOPS. Compute/bandwidth crossover at C ≈ 70–100; chunks ≥ 64 tokens read nearly all experts (≈ 29 GB per chunk). C ∈ {512, 1024, 2048}. Global attention prefill at 128K ≈ 0.8 PFLOP ≈ 80 s; at 512K ≈ 16× ≈ 21 min [E]; split into command buffers below the P19 watchdog cap.

**Debug-only PSOs:** tap/epilogue variants; attn_probs_recompute; decomp_share_reduce (optional 4-tap axis D8, 24-head axis D9); lens_unembed_M48; stats_reduce; fd_jvp_pair (X32 plan, §8.7); state_snapshot_write (H5).

### 6.5 Kernel rules
- No float atomics. Integer atomics only for bucket counts, then a stable sort.
- Reduction trees fixed by (length, static config), as **C-mode choices** recorded in cspec (not SGLang parity, §2 errata): GEMV/GEMM 1024-wide K groups in order (K=2304: 2×1024+256; K=4608: 4×1024+512); attention absolute-aligned 256-key chunk partials, sink-seeded left fold; MoE combine in slot order.
- Fast math off; explicit fma() only; P17c checks for implicit contraction.
- C-mode KV is BF16; fp16 KV only behind C3 + L1 bitwise check, effectively FAST-only.
- Batch twins M = 2..8 use the M = 1 tree (Strata M_INVARIANT, +30% at 2 slots [SR]). No M > 8 decode twins; B ≤ 8.

### 6.6 Megakernel (P3 priority, experimental)
Would remove ~1.5 ms of barriers/token [E]. Metal gives no forward-progress guarantee and the macOS GPU watchdog applies (P19). Build only after M8. Ship only if ≥ 8% faster with zero hangs **and zero watchdog/interactivity kills** over 10^6 tokens, display on and off.

### 6.7 PSO and variant explosion [E]
~25 families × 2 dtypes × 4 M-twins × ~3 debug variants ≈ 600 PSOs; split counts, L, chunk indices are runtime args. 50–200 ms/compile → 0.5–2 min cold [E]. Mitigations: MTLBinaryArchive keyed by metallib hash + OS build; prod/debug archives built ahead in build.rs; precoded graphs per (plan, B) lazily with LRU. M5 exit: cold ≤ 30 s, warm ≤ 2 s.

---

## 7. Runtime

### 7.1 Memory, KV tiers, disk

**RAM budget.** Wired ≈ 48 GB assuming the default 75% cap [E]; P10 measures recommendedMaxWorkingSetSize.

| Resident item | Size | Label |
|---|---|---|
| Text weights | 18.9 GB (19.53 GB file − 0.64 GB vision) | M hdr |
| FAST additions | +0.7 GB int8 trunk, +0.46 GB int8 head; BF16 dense copy leaves residency | E |
| Local rings | (10+10T) × R_min(C,k) × 4 KB/seq: 0.16 GB decode-only (R=1024), 0.48 GB at C=2048 | E |
| Conv state | ≈ 1.83 MiB/seq (bf16 assumed) | E |
| Global KV | (2+2T) × 4 KB per token; 32 KB at T=3; 16 GiB at 524,288 | S HF-B; M-derived |
| H5 state snapshots | ≈ 23 KB per (visit, token) when enabled | E |
| Scratch | ~1–2 GB | E |
| Capture rings | 256 MB default | E |

- ~26 GB left for KV ≈ 800K tokens BF16 global KV at T=3 [E]. E1 at T=8 uses 72 KB/token global KV and 108 slots; PL1 sizes accordingly.
- Pages: global KV in 16 KB pages, CoW refcounts for fork/patching. Local state = rings.
- Residency: one MTLResidencySet for weights, heartbeat requestResidency (ggml pattern [S]), prefault at load.

**Weight pack.** ix-weights validates the header (ix-core-v2), repacks 16 KB-aligned for newBufferWithBytesNoCopy; experts expert-major with w13 rows interleaved; scales interleaved per 128 B line if P2 favours it. pack.manifest: per-tensor sha256, HF commit SHA of Base (and instruct if downloaded), SGLang SHA ffc106df. maxBufferLength unknown; split views if needed.

**SSD tier.** Prefix snapshots and capture stores only, never weights. Snapshot = contiguous 16 KB-aligned file with global KV + rings + conv states of all visits; 100K restores in ≈ 0.6 s at 6 GB/s vs ≈ 80–100 s re-prefill [E]; P11 measures.

**Disk ledger (new; PL1 extended to SSD).** 325 GB free [M], shared with other agents.

| Item | Size [E] |
|---|---|
| Base safetensors | 19.5 GB [M] |
| Base pack | ~19 GB; original safetensors deleted after hash-verified pack (re-downloadable by HF commit SHA), decision D13 |
| FAST packs | ~4 GB |
| Instruct (if D5) + pack | ~20 GB (+ ~20 GB transient) |
| DSpark mtp.safetensors | 0.64 GB [S HF-I] |
| FineWeb shards | a few GB (shard sizes unknown) |
| GF capture store | ~19 GB |
| Dictionary-learning activation buffers (E17–E19) | 50–150 GB, quota-capped |
| Prefix snapshots | ~3.4 GB per 100K ctx, LRU-evicted |
| Tuned-lens statistics | ~4 GB |

Per-run-store quotas, LRU snapshot eviction, and a pre-start check: ix-jobs refuses to start a job whose projected bytes exceed (free − 50 GB reserve).

**Co-residency.** Python X reference peaks ≈ 8 GB [E]; ix-cemu similar (layer-streamed). Co-resident with the engine only for short teacher-forced comparisons; long comparisons via dumps. Golden runs and benchmarks never overlap.

### 7.2 Scheduler
- Single process; GPU stream precoded per (plan, B).

| Host job | Core |
|---|---|
| Tokenizer (streams into prefill chunks) | P-core |
| Stop-check, capture writer, suffix-tree drafter, top-p tail if moved to CPU | E-core |

- **Decode:** one command buffer per token; first chunk committed early (Strata +2.5–3.3% [SR]); P7e decides ICB vs argument-table replay.
- **Batching:** continuous admission for B ≤ 8; clean/corrupted pairs and lens virtual sequences share prefix KV pages.
- **Pass-major scheduling not pursued** (59 MB dense + experts exceed likely SLC ~48 MB [secondary source]); P3 may reopen.
- **Capture batching:** docs packed into prefill chunks.
- **Watchdog-aware command buffers (new).** P19 measures the maximum command-buffer duration before kIOGPUCommandBufferCallbackErrorTimeout or an ImpactingInteractivity error, with display on and asleep. The planner caps every command buffer at a measured fraction (default 25%) of that limit; long prefill chunks and global-attention sweeps are split and resumable. Long jobs run under caffeinate -dimsu with the display asleep; display state is recorded in machine.json and in each manifest. WindowServer compositing perturbs benchmarks: benches record display state and reject runs where it changed.

### 7.3 Length-aware planner (ix-plan; Lean spec Host/Planner.lean)

~~~
Plan = { phase prefill|decode, chunk C, M-twin (<=8), GEMM class (GEMV twin | mma | scalar-tree per P18), trunk fmt,
         global KV dtype, chunk grouping P(L), local ring = R_min(C, k_max), T, spec {off|suffix(k)|dspark(k)},
         capture mode, snapshots on/off, cmdbuf cap, mode C|S|FAST|X32, plan_id }
~~~

**Cost model** (§9.3). Minimise T_pre(L_in) + Σ_{t<L_out} T_tok(L_in + t) + T_capture subject to PL1 (RAM and SSD), capture bytes/s ≤ BW_ssd, cmdbuf duration ≤ P19 cap, and in C-mode only plans with identical per-element trees (R2).

**L_out estimate (new).** L_out = min(max_new_tokens, an EOS-hazard prior per prompt source learned from past runs), re-estimated online every 128 tokens. Base rarely emits EOS 199999, so when no prior exists L_out defaults to max_new_tokens.

**Short-prompt TTFT (corrected).** A step with M tokens pulls U(M) experts per visit, U(n) = 128·(1 − (120/128)^n) under uniform routing [E]. Bytes per step ≈ 2.7 + 0.92 + U(M)·0.23 GB (44 × 4.48 MB + 4 × 8.2 MB ≈ 0.23 GB per unit of U).
- **Four** M=8 GEMV-twin steps: U(8) ≈ 51.6 → ≈ 15.5 GB each, ≈ 62 GB total ≈ 129 ms [E].
- One forward over 32 tokens: U(32) ≈ 112 → ≈ 29 GB ≈ 60 ms [E], plus G·t_barrier ≈ 360 × 5 µs ≈ 1.8 ms, plus tokenisation and first-token sampling.
- Rule: one forward over the whole prompt. Kernel class: M ≤ 8 GEMV twins; 9 ≤ M ≤ 64 uses the mma path **if** P18 options 1 or 2 hold, else the scalar-tree GEMM (§8.4 option 3), whose speed is unknown until P18/P6. TTFT target restated after P7 and P18; aspiration ≤ 80 ms.

**Plan grid** (all [E], tuned in M8):

| Regime | Choice |
|---|---|
| L_in ≤ 8 | one M-twin pass |
| 8 < L_in ≤ 4K | one chunk, C = bucket(L_in) |
| L_in > 4K | chunks of 2048; larger while cool, smaller as η_th drops; cmdbuf cap |
| Decode L < 1024 | rings filling |
| Decode 1K..L* | weight-bound; global attention P(L) = ceil(L/256) chunks, grouped in √2 buckets |
| Decode > L* | KV-bound; FAST may use fp8 global KV (gated); spec decode attractive |
| B = 2..8 | multi-row twins, throughput B/T_tok(B) with U(B); no spec decode at B > 2 |
| Teacher-forced capture | prefill-only plans, docs packed, capture ≤ BW_ssd |

**Re-plan triggers:** L crosses 1024; L crosses 8192 (τ live; R3 bit-exact); chunk-group bucket changes; L crosses L*; thermalState changes; display state changes; capture mode changes; every 128 tokens (spec EWMA, L_out re-estimate). Hysteresis ±5–10%. Plan switches bit-neutral in C-mode by R2. PSOs pre-created for every reachable plan.

### 7.4 Long context (128K–512K)
Prefill at 512K ≈ 21 min [E]: persistent prefix snapshots on SSD; long shared prefixes prefilled once and CoW-forked; resumable chunked prefill (checkpoint every N chunks); thermal-aware pacing (P12); every command buffer under the P19 cap; display asleep. Decode at 512K reads 16 GiB KV/token → ~3–4 tok/s C-mode [E]; FAST fp8 global KV ~2×.

### 7.5 FAST mode
- **Gate.** Mean KL(C ‖ FAST) < 5e-3 nats/token and top-1 ≥ 98.5% on a pinned 1M-token FineWeb slice, **and** L5 eval accuracies within 1 point absolute of C-mode on each task (choices; recalibrated after M2).
- **Fallback ladder:** (1) int8 on wq, gate_attn, wo only (~1.0 of 1.36 GB savings [E]); (2) full int8 trunk; (3) int8 head; (4) 4-bit trunk.
- Fast math per kernel, measured by P17.
- FAST results never enter interp results unless labelled.

### 7.6 Speculative decoding for Base (default off)
Verify cost r(n, L) = f_a + f_e·U(n)/8, f_e = expert-byte share. Short ctx C-mode f_e ≈ 0.33 → r(4) ≈ 1.87; FAST f_e ≈ 0.48 (worse); at 128K r(4) ≈ 1.5 [E]. Expected gain 1.2–1.6× in a good regime [E].
1. Measure U_emp(n) per visit (P14) and α per source.
2. SuffixDecoding / prompt lookup [S arXiv 2411.04975]: speculate only when P_match·E(k) > r(k+1) − 1; never pad unfilled slots (SGLang over-emitted token 0 ~11× [S "Lossless Illusion"]); fresh uniform per position (vLLM reuse bug [S same]).
3. Instruct DSpark head on Base: 635.8 MB mtp.safetensors reads features at visits [5, 23, 41, 48] [S HF-I mtp_config]; Strata found DSpark slower at T=1 on M3 Max (17–19% acceptance [SR]); rnn_hidden form unknown. **Window convention:** SGLang returns window for DSPARK and window − 1 otherwise from get_attention_sliding_window_size [S inkling2.py:542], i.e. it appears to attend 1025 keys under DSPARK unless the FA backend convention differs in verify mode. Read the FA backend's convention for both modes before porting; the engine stays at exactly 1024 keys incl. self in all modes; record as a known SGLang difference; treat SGLang DSpark comparisons as suspect until resolved.
4. Pass-1 + coda self-draft (research only; α from the coda lens; worthwhile if α > 0.9).

**Rollback:** truncate global KV; ring sized R_min(C, k_max) (S2); conv state kept per drafted position and selected at the accept index; messages need none.
**Modes:** standard rejection sampling; repro mode argmax(log p + Gumbel(seed, pos)) equal to non-spec sampling path for path. CI: spec-on == spec-off bitwise in greedy and Gumbel modes (depends on R2).
**Kill:** gain < 1.15× at L ≤ 8K → off below L*.

---

## 8. Interpretability and debug layer

### 8.1 Site model
- **Address:** (run, seq, pos, visit ∈ [0, 12+12T), layer, pass, sub ∈ {attn_res, loop, attn, moe, block, out}, stream ∈ {Q,K,V,MoE,out}, name). Alias: L12.p1.loop.kappa.Q = visit 24.
- **Scopes:** @visit; @layer (all passes of a shared-weight layer); @pass. Different experiments; manifest records the scope.

**Sites:**
- attn_res: src[j], rms[j], logit[q][j], alpha[q][j], x.
- loop: beta[s][j], m[s], n[s], h[s] (rank 64), Fh, Gh, kappa[s], gamma[s], xprime[s].
- norm: xi_q, xi_k, xi_v, u_hat.
- attn: q, k_raw, v_raw, a_dyn, k_conv, v_conv, tau, q_hat, k_hat, v_hat, r_hat, sink_z, lse, gate, a, attn_pre_sconv, o_attn; o_attn.taps[0..3] (D8); **o_attn.heads[24]** and heads×taps (D9, new); probs via reducers or recompute.
- moe: router_logits, sel, topk_ids, topk_w, margin, act[8×1152], expert_out[8], F_raw, o_moe, o_moe.taps.
- block: partial_after, blocks[i], rho[k] (D2).
- state: **snapshot(𝔅, P, bank) per (pos, visit)** (H5, new).
- out: alpha_out, y_pre_norm, logits_pre_cap, logits.
- global: weights.* (read-only dequant views), kv[visit][pos], conv_state[visit].

### 8.2 Intervention primitives (HookIR)
~~~
tap s => sink | subst s <- e(s, earlier sites, consts, cache C) | reduce s => agg | fork (v,pos) => k
~~~
Derived: ablate_zero, ablate_mean(μ_s), steer(+a·d), patch(from=C, mask); force_route(ids, w); cut_loop (κ←1, γ←0); force_beta(onehot); msg_source(pass p′ | prompt r | zero); coord(s, 2026|2027, v); passes(T) (research flag, ignores is_varloop); kv_share(policy per pass); skip(layer | pass); sae_splice (delta form, H3: −0 canonicalised, Inf/NaN guarded). Python lambdas are traced into HookIR expressions; arbitrary callbacks force a host round trip and mark the run non-verifiable.

### 8.3 Overhead tiers
1. Production plan: no hooks; PSO set recorded; CI asserts unchanged.
2. Blit taps on values already in memory (partials, x′, A, F, logits).
3. Epilogue variants via function constants for fused-away values (α, r, β, h, κ, γ, o_w, router logits, acts); same rounding sequence, proven bitwise by L1; throughput measured in P15 (est. 0.6–0.9× fused).
4. Recompute kernels for O(T²) sites.
5. Substitution plans: separate cached plans.

Unfused **interp plan** (M3) materialises every site (est. 0.3–0.5× fused prefill [E]); stays authoritative: fused plans must match it bitwise.

### 8.4 Determinism contract, including prefill = decode and OS drift
- **Contract key:** (pack hash, PSO hash set, metallib hash, OS build, Metal compiler version, GPU driver version, tuned.lock). G2 holds within a key.
- **OS drift (new).** Each run store keeps the AIR/metallib and the generated/handwritten MSL. A golden token-stream fingerprint (fixed prompts, C-mode, logit hashes per step) is recorded per OS build and re-run at boot; a mismatch flags the build as a new contract key and marks old manifests "cross-OS: within tolerance unless re-verified". Recommend pausing automatic macOS updates during campaigns (user decision D14; this plan never changes OS settings itself). MTLBinaryArchive is keyed by OS build so silent driver recompiles are detected via the fingerprint.
- **Prefill vs decode.** Prefill GEMMs use mma8x8 with an undocumented tree. P18 measures (a) mma row independence and run-to-run determinism, (b) whether a scalar fma order reproduces mma bits.
- **Ladder:**
  1. If (b): decode GEMVs emulate the mma per-element tree (and cspec/ix-cemu adopt it); full contract.
  2. Else if (a): decode runs mma-shaped tiles with M padded to 8; P6 measures cost vs tuned GEMV; if > 15%, option 3.
  3. Else: canonical scalar-tree GEMM in C-mode prefill for research runs; fast prefill labelled "within tolerance".
- **Attention:** prefill and decode both compute the A1 chunk-partial form over absolute-aligned 256-key chunks with the same QK dot tree over d = 128; prefill tiles are aligned to those chunks; running-max FA is not used in C-mode.
- M4 gate, not M3. M3 requires decode = decode and prefill = prefill under batch and plan changes.

### 8.5 Capture store, replay, time travel, jobs
~~~
run_<uuid>/manifest.json  contract key, model+tokenizer sha, HF commit shas, SGLang sha, engine git sha, plan_id per step,
                          mode C|S|FAST|X32, T, term + hash, site schema, seed, machine.json (incl. display state),
                          job shard map, disk-ledger reservation, -0 canonicalisation sites
tokens.u32  index.bin  sites/<site>.bin (4 KB header; token-major, fixed stride, 16 KB-aligned chunks; numpy.memmap-able)
sparse/<site>.{ids,vals}  stats/<site>.npz  kv/  snapshots/  state/ (H5)  shards/done.bitmap  metallib/  msl/
~~~
- Writer: shared-storage rings → E-core thread, pwrite + F_NOCACHE; backpressure blocks by default.
- Sizes [E]: every o_w 442 KB/token bf16; neuron acts 885 KB/token; shares only ~60 KB/token; GF 13,233-token full capture ~19 GB.
- Replay log: scheduler events, tokens, RNG counters, edits, per-step logit hashes; on divergence hash every visit and bisect to the kernel; MTLCaptureManager on any step.
- Time travel: global KV append-only, CoW forks; ring/conv evictions logged ~160 KB/token [E], checkpoint every 256 steps; test restore(t)+replay bitwise.
- ix-jobs: idempotent doc-range shards, fsync + done bitmap, resume skips done shards; thermal/sleep pauses recorded; background load marks timing only; disk-ledger check before start.

### 8.6 Tracing
os_signpost → Perfetto JSON (tracks: plan, step, visit, kernel; bytes/FLOPs from .meta.json → per-visit rooflines). MTLCounterSampleBuffer at stage boundaries (Apple GPUs lack dispatch-boundary sampling [S slang-rhi #963]). ProcessInfo.thermalState and IOReport power (private API, flagged); powermetrics needs user sudo (D8). Watchdog/interactivity errors logged as first-class events.

### 8.7 Gradients and lenses
**Tier A, in-engine forward:** capture, patching, steering, routing forcing, κ/γ/β surgery, SAE splices, lenses, reducers.
- **FD-JVP runs in the X32 plan** (fp32 storage at all refmath bf16 points), not C-mode: in C-mode bf16 storage (~3 significant digits) over 48 visits would dominate (f(s+εd) − f(s−εd))/2ε. ε is swept and reported against X32; paired runs are virtual sequences sharing a prefix (fd_jvp_pair). Routing flips across ±ε are detected (RT1 margin) and those samples dropped or reported.

**Tier B, true gradients.** M0.5 probes: (1) does mlx quantized_matmul with nvfp4 mode support vjp/jvp w.r.t. x; (2) peak memory with layer-wise gradient checkpointing at 1K tokens. Dequantised bf16 experts would take ~26.4B × 2 B ≈ 53 GB [E] and do not fit, so gradients must go through quantized ops or per-layer dequant. If either probe fails, write Metal JVP kernels for linear and pointwise ops in M7 (simple), and push VJP to Tier C. Attribution patching and AtP* run on whichever path works.

**Tier C (M12).** ITL-derived JVP/VJP kernels with derivative rules proved over ℝ.

**Tuned lens without a 170 GB dump:** stream the engine over 23,750 docs accumulating XᵀX, XᵀY in fp64 per site (48 × 2 × 42 MB ≈ 4 GB); closed-form ridge init; short KL fine-tune on 2,000 docs. Pre-registered primary = Belrose-style KL-trained lens (ridge init is only an initialisation); ridge-only reported as robustness (§8.8 PREREG).

**Coda lens:** run L18–23 from a supplied (𝔅, P) with scratch KV for visits 42–47; lens sites as virtual sequences; ≈ 6/48 forward per site per doc [E]. Primary substitution site pre-registered (GF does not specify it [S GF]).

### 8.8 Goodfire reproduction (M0.5 provisional on MLX; M2 on reference; M4 on engine, Base)

GF's model is not stated; likely instruct but unknown [S GF]. **Base is the exit target.** Instruct is gated: the Base-vs-instruct weight-cosine report (every query, controller, w2 column; needs weights only) runs in week 2; instruct GF reproduction runs in M6 only if cosines show meaningful drift (threshold pre-registered) or the user wants exact GF parity (D5).

**Pre-registration (new).** Before any Base run, interp/PREREG.md fixes: primary coda-lens substitution site; primary outlier tensor (one of RMS-normalised partial, block, x); both d2027 index conventions; tuned-lens primary variant; metrics and noise-floor rule; the instruct-drift threshold. Alternatives are reported as robustness checks only.

| GF item | Mechanism | Cost [E] |
|---|---|---|
| Data | FineWeb sample-10BT, 1–2 pinned parquet shards with hashes; seeded sampler; 400 docs / 13,233 tokens; truncation "first 33 tokens after BOS" + full-doc variant (D9); lens sets 23,750 train / 1,250 eval | few GB download |
| F4 information flow | decomp_share_reduce per reader stream (Q,K,V,MoE) incl. **s_ρ distribution in every figure**; mean s_w per (reader, writer) | < 1 min engine; overnight reference |
| F5/F6 writer→reader cosines | per-layer dequant of w2 columns (128 × 1152 = 147,456 columns × 2304 × 4 B ≈ 1.36 GB fp32 per layer; 3,538,944 columns total ≈ 32.6 GB if done at once, so never at once) × (56 + 48) queries; streaming top-k; top 0.001%, \|cos\| ≥ 0.30; GF reports 3,490 pairs [S] | ≈ 368M dot products × 2304 ≈ 8.5e11 MAC ≈ 1.7 TFLOP: seconds on GPU, minutes on CPU; weight-only, runs in week 2 |
| Outlier stats (+32.4, 46% of ‖·‖²) | stats_reduce on the pre-registered primary tensor; other two as robustness; coords 2026 and 2027 | negligible |
| F7 d2027 writers | coordinate taps on o_attn, o_moe over 96 sublayer visits; expect spikes at L17 in p0–p1 and a negative spike in p2 [S GF] | negligible |
| F8 cross-loop β | beta taps p1, p2, all 4 streams | negligible |
| Gap analysis u·δ | taps on v̂2, v̂3 + u_s rows (queries × H^-½) | small |
| F9 lenses | logit (lens_unembed_M48), tuned (§8.7), coda; top-50 inclusion, mass on model top-50 | hours |

**Noise floor.** A/B difference real only if > max(95% bootstrap CI over docs, 3× numeric drift), numeric drift = same metric in C vs X (ix-cemu vs Python X).

**Exit.** Qualitative match on F4 (recency bias, β favouring block 3), F7, F8 on Base. F9 numbers reported without asserted ordering. Absolutes side by side, not expected to match.

### 8.9 Extension experiments
- **E1.** T ∈ {1..8} on non-varloop Base: NLL, KL to T=3, **L5 task accuracy per T**, d2027 and β trajectories; compare with TML-d24-varloop-research and its 1-vs-3-pass gsm8k numbers [S mdx:89]. KV/slots sized as functions of T (global 2+2T, slots 12+12T); not anchorable by the CUDA day (SGLang refuses T ≠ 3 on Base [S task brief]).
- **E2.** Loop-counter probe: time-shift messages; clean-up at T=4; linear probe of pass identity from x′. Settle A4 first.
- **E3.** Message ablation/patching: cut_loop, force β₂/β₃, counterfactual m, coordinate-wise patching of v3 (d2027 alone vs top-5) → β → logits.
- **E4.** Steering d2027.
- **E5.** Controller geometry: SVD of P, F, G; κ/γ distributions; single-direction ablations.
- **E6.** Routing across passes: Jaccard of top-8, entropy per pass, pass-specialised experts, forced-routing replay.
- **E7.** KV per pass: CKA/cosine; attention shift; share-cache trade-off. Savings: core layers 3×; overall global KV 8 → 4 visits (2×) and local rings 40 → 20 visits (2×) [M-derived: 20 local physical layers].
- **E8.** Exact DLA through depth (D7); path patching on depth-wise vs cross-loop edges.
- **E9.** Short-conv token mixing (D8), incl. dynamic k/v taps on L5, L11, L17, L23.
- **E10.** Writer/reader analysis extended to wo columns, **per-head writers (D9)**, sconv taps, controller rows; activation-weighted writers.
- **E11.** Adaptive early exit: gate p2 on coda-lens agreement; KL, L5 accuracy and speedup.
- **E12.** Long-context loop dynamics to 512K.
- **E13.** Fixed-point behaviour: ‖v3^[p] − v3^[p−1]‖, contraction ratio vs T.
- **E14.** Quantisation vs mechanism: C vs S vs X (and X32).
- **E15.** NDIF Looped Lens Challenge parity (per-pass tuned lenses, FD-JVP J-lens in X32, coda-lens sites).
- **E16.** Base↔instruct drift via DSpark acceptance at visits [5, 23, 41, 48].
- **E17 (new). Cross-pass crosscoder** on v2/v3 or x′ per stream, features shared over p0/p1/p2. Buffer: shuffled activations on SSD under disk quota (~2304 × 2 B × 3 passes ≈ 14 KB/token/site [E]; 10M tokens ≈ 140 GB per site, so subsample sites/tokens to fit the ledger). Training on MLX, time-sliced with the engine; throughput [E] unknown until measured. Eval: reconstruction MSE, splice ΔNLL through all 48 visits via sae_splice.
- **E18 (new). Per-visit MoE transcoders** (input: MoE-read output; target: o_moe), selected visits first (L17 p0–p2, coda). Same buffer/eval plan; splice ΔNLL and L5 deltas.
- **E19 (new). Attribution graphs** via frozen-coefficient DLA (D7) + transcoders (E18) + per-head writers (D9); validated by intervention (subst on graph nodes) not just attribution scores.

---

## 9. Hardware probes, cost model, autotune

### 9.1 Already measured [M]
perflevel0.physicalcpu = 12, perflevel1 = 4; P-cluster L2 16 MiB, E-cluster 4 MiB, P L1d 128 KiB; pagesize 16384; cachelinesize 128; memsize 68719476736; iogpu.wired_limit_mb = 0; cargo/rustc 1.97.0, zig 0.15.2, uv 0.12.5, Apple metal 32023.883; not installed: elan, lean, lake, nix.

### 9.2 Probes
**Rules:** write machine.json (sysctl, MTLDevice limits, pmset, thermalState, display state, OS build, Metal compiler version); 5 warm-up + 30 timed; p10/p50/p90; reject if CV > 5%, thermal or display state changes, or background load detected (other agents share the machine [S AGENTS.md]); retry rejected runs at quieter times rather than loosening CV; correctness vs fp64 before timing; interleaved A/B. The probe harness uses the same ix-metal glue as M3 (not throwaway).

**Ranked schedule:** M0 = P1, P7, P10, P11, P19, NP1, NP2 (decide byte/barrier model, memory, watchdog, FTZ, simd determinism). M0.5 = MLX gradient probes (§8.7), P9b. Early M3 = P4, P17, P18, NP3, NP4, P2, P5, P6 (need real kernels). Later = P3, P12–P16.

| ID | Measures | Decides | When |
|---|---|---|---|
| P1 | DRAM read/write/copy/triad 1 MB–32 GB, widths, shared vs private | BW_eff(ws), SLC knee, G4 formula | M0 |
| P2 | 8-of-128 expert-slab gather in NVFP4 layout | scale interleaving | M3 |
| P3 | SLC reuse window | redundant prologue; pass-major | M5 |
| P4 | mma8x8 peak half/bf16/f32; tiled GEMM | F_eff; D3 | M3 |
| P5 | NVFP4/MXFP8 decode ALU cost | decode variants | M3 |
| P6 | Expert GEMV M=1..8; grouped GEMM with real histograms; mma-padded decode vs GEMV | T_moe; §8.4 option 2 | M3 |
| P7 | dispatch/barrier/cmdbuf cost; ICB vs argument tables; concurrent dispatch | t_barrier; ≤ 250 groups; replay; G4 formula | M0 |
| P8 | GPU→CPU flag latency | stop-check lag | M5 |
| P9 | P vs E host tasks; tokenizer on 1M tokens | placement | M5 |
| P9b (new) | Accelerate/SME sgemm/dgemm throughput; which GEMM backend torch uses here | Python X reference speed (switch to numpy+Accelerate if torch underuses SME) | M0.5 |
| P10 | recommendedMaxWorkingSetSize; residency eviction | RAM budget | M0 |
| P11 | SSD seq/random read; capture write BW; mmap faults | load, snapshots, capture cap | M0 |
| P12 | 15-min thermal soak, AC and High Power | η_th(t), pacing | M5 |
| P13 | power (IOReport / user-run powermetrics) | J/token | M5 |
| P14 | U_emp(n), cross-pass expert overlap | spec/batch gates | M4 |
| P15 | capture overhead per tier | debug cost | M4 |
| P16 | fixed vs free split cost | determinism tax | M5 |
| P17 | fast-math-off cost; (c) implicit contraction; cspec polynomial cost | A-CONTRACT; D1 pivot (>10% → decide D1 then) | M3 |
| P18 | mma8x8 (a) row independence + determinism; (b) scalar-tree emulability | §8.4 ladder; TTFT kernel class | M3 |
| P19 (new) | max command-buffer duration before timeout / ImpactingInteractivity, display on vs asleep vs external | cmdbuf cap; megakernel feasibility | M0 |
| NP1 | FTZ fp32/fp16 add, mul, fma, convert | A-FTZ; cspec FTZ flag | M0 |
| NP2 | simd_sum determinism, 1000 reruns | A-SIMD | M0 |
| NP3 | precise:: ULP vs FloatLib | A-ULP | M3 |
| NP4 | bf16 conversion RNE | A-RNE | M3 |

### 9.3 Cost model
~~~
T_tok(B,{L}) = Σ_v max(Bytes_v/BW_eff, Flops_v/F_eff) + G·t_barrier + T_head(B) + T_sample + t_sync
Bytes_v      = W_dense_v(fmt; p>=1 adds 4.7 MB controllers) + U_v(B)·w_exp_v + Σ_i KV_v(L_i) + ring 4 KB·min(L,1024)
               + snapshot_v (if H5 snapshots on)
T_pre(C,L0)  = Σ_v max((W_dense_v + U_v(C)·w_exp_v + KV_read)/BW, (2C·P_v + A_v(C,L0))/F) + G·t_barrier
A_v          = 4·C·(L0 + C/2)·24·128 (global); 4·C·1024·24·128 (local);  BW, F × η_th(t)
U(n)         = 128·(1-(120/128)^n) until P14 gives U_emp
visit sets   = functions of T (global 2+2T, local 10+10T)
~~~
Inputs from .meta.json, P1/P4/P6, P7. M8 exit: ±10% across the grid.

### 9.4 Autotune
Search only proven-template parameters; in C-mode only those leaving the per-element tree unchanged (R2), so tuning cannot change bits; FAST may vary anything under the gate. Prune > 1.5× roofline-worse, successive halving 3 → 10 → 30; each candidate passes K1 (once ITL exists) and an L2 bitwise check vs ix-cemu. Cache ~/.cache/inkling-engine/tune.db keyed by (IR hash, RTree hash, shape bucket, dtypes, registryID, OS build, Metal version, power mode, display state); hard invalidation on OS/compiler change; soft invalidation on > 1.2× p50 drift for 50 samples at nominal thermals; tuned.lock pins configs for research.

---

## 10. Repository layout

~~~
inkling-engine/
  TRUST.md  ASSUMPTIONS.md  PLAN.md  DISK.md
  lean/spec/      lean-toolchain = leanprover/lean4:v4.37.0; lakefile.toml requires FloatLib (pinned commit);
                  mathlib resolved from FloatLib's manifest (rev b19a33db, tag v4.37.0); TorchLean only if same rev
    Spec/{Model,AttnRes,Loop,Moe,Attn,Conv,Quant,Decomp,Facts,Cache,Hooks,HookIR,Routing,SpecDecode}.lean
    Tile/{Syntax,Scalar,Sem,SemR,SemBits,RTree,Schedule,VC,EmitMSL,ParseMSL,Roundtrip}.lean
    Tile/Rewrite/{Fuse,SplitK,ChunkSoftmax,DequantFold,TauElide,Layout}.lean
    Tile/Kernels/{DenseGemv,ExpertGemv,ExpertGemm,AttnChunk,AttnPrefill,AttnRes,Ctrl,Rms}.lean
    Host/{KvSlot,Ring,Alloc,Planner,Capture}.lean
    Exe/{EmitPlan,EmitStructure,EmitKernels,InklingRefF64}.lean   ffi/st_reader.c
  lean/anneal/    Anneal's pinned toolchain, no Mathlib; IxCoreScalar/{Model,Spec,Proof}.lean
  rust/crates/  ix-core-scalar (no_std, Profile v1; receipts/)  ix-core-v2 (receipts-v2/ or verus/, kani/)
                ix-cemu  ix-weights ix-metal ix-kernels ix-model ix-plan ix-trace ix-jobs ix-spec ix-py ix-cli ix-probe
  kernels/        handwritten MSL (#include generated/cspec.h)
  generated/      cspec.h cspec.rs; ITL output *.metal *.vc.lean *.meta.json (checked in)
  golden/         uv project: cspec/ops.toml + gen; ref/{inkling2_ref,dequant,profile_s,tokenize}.py (profiles X, X32, S)
                  mlx_scope/ (M0.5)  certs/ (Q1 table, Q2 scan)  dumps/  tolerances.toml
                  cuda_day/ (patched SGLang harness, CPU-mock dry run, manifest: SM, driver, image digest, flags, MoE backend)
  interp/         PREREG.md  evals/ (L5 harness, pinned datasets/templates)
                  gf_repro/{fig4_flow,fig5_6_weights,fig7_d2027,fig8_beta,gap,fig9_lens}.py
                  ext/{E1..E19}.py  noise_floor.py
  data/           fineweb shard list + hashes, samplers, pinned doc-id lists
  bench/ probe/   grid.toml results.jsonl machine/ thermals/ protocol.md
  vm/anneal-x86/  Nix/Lima/UTM recipe
  justfile        gold | cemu | test | e2e | lean | vc | emit | self-bitwise | anneal | probe | tune | bench | soak | eval | repro
~~~

**Gates:**
- just lean: builds both projects; rg -n 'sorry|admit|axiom|native_decide' against an allowlist (no project axioms allowed); #print_axioms audit.
- just emit: fails on uncommitted diff in generated/ (incl. cspec.h/cspec.rs).
- Pre-commit: test, lean, L1-small, L2 on changed kernels.
- Nightly: e2e, L1 full (PL1-constrained), bench, anneal, OS fingerprint.

---

## 11. Milestones (one engineer ~40 h/week plus agents; serialized calendar)

Agent lane: Lean boilerplate, tests, transcription, probe harnesses, eval harness. Human lane: kernels, numerics, proofs. Efforts [E].

| # | Weeks | Milestone |
|---|---|---|
| M0 | 1–2 | Bring-up |
| M0.5 | 2–4 | MLX microscope (provisional) + weight-only science |
| M1 | 3–8 | Golden X/S reference + CUDA anchor + Anneal spike |
| M1b | 7–10 | cspec + ix-cemu |
| M2 | 10–11 | Reference science, C-vs-X band, eval baseline, Lean v0 |
| M3a | 12–17 | Decode-only C-mode engine, B=1 |
| M3b | 18–22 | Prefill, batch twins, L1 bitwise, capture/replay |
| M4 | 23–25 | Goodfire on engine (Base) + determinism contract + Tier-0 Lean |
| M5 | 26–30 | Fast decode + FAST |
| M6 | 31–35 | Extensions wave 1 (+ gated instruct A/B) |
| M7 | 36–39 | Fast prefill, patching, long context |
| M8 | 40–42 | Planner + autotune |
| M9 | 43–49 | ITL S0 → S1 |
| M10 | 50–53 | Host proofs + Anneal (scope set by spike) |
| M11 | 54–56, optional | Spec decode |
| M12 | open | Extensions wave 2 (E8–E19), Tier 2/3, megakernel |

**M0 (1–2): bring-up.**
- Download Base, pin HF commit SHA, hash, check 1244-tensor inventory. Instruct download only if D5.
- Tokenizer parity on 10K docs; BOS behaviour.
- Probes P1, P7, P10, P11, P19, NP1, NP2 only.
- Install elan; build lean/spec at v4.37.0 with FloatLib's mathlib rev; check TorchLean manifest; budget 1 week Lean ramp-up overlapping M1.
- objc2-metal: MTL4CommandQueue and argument tables available? else Metal 3 fallback.
- Check mlx-lm PR #2086 (open, unmerged) and llama.cpp load **Base** with 3 passes and no MTP; record tok/s and logits.
- Fetch full inkling2_attn.py, sconv.py, inkling2_sconv.py, FA backend window code, DSpark rnn_hidden source into refsrc/.
- Book CUDA rental (D4).

**M0.5 (2–4): MLX microscope, provisional.** Kill: if mlx-lm #2086 cannot load Base within 3 days, drop M0.5 except the weight-only items.
- Week 2: standalone dequantiser → F5/F6 (per-layer, streaming top-k) and Base-vs-instruct weight-cosine report (needs instruct weights only for this read; can stream tensors without a full pack).
- Weeks 2–4: Python capture of α/β/κ/γ/o_w in the MLX port; F4, F7, F8, logit lens, labelled "provisional, anchored to mlx".
- MLX gradient probes (nvfp4 vjp/jvp; checkpointed peak memory); P9b.
- Write interp/PREREG.md before the first Base capture.

**M1 (3–8): golden reference + anchor (critical path).**
- golden/ref, layer-streamed, profiles X, X32, S. Profile S reproduces the exact backend pinned for the CUDA day.
- Exhaustive Q1 table check (16×256) and Q2 scale scan in Rust/Python = M1 gate (Lean proofs later).
- Weeks 3–5: patched SGLang dump harness: --disable-cuda-graph, unfused prefill-only capture path, hooks at refmath sites, both prefill and decode dumps for the same tokens; dry-run on a local CPU mock.
- Weeks 3–4: Anneal spike (§5.3), 3–5 days.
- Week 6 (CUDA day): one **B200** (SM100, native block-scaled path) at TP1/EP1; TP1 on B200 is not a published recipe (data-center recipes are TP4/EP4 [S mdx:93]), so same-day fallback is an **RTX PRO 6000** at TP1/EP1, a published recipe [S mdx:109]. Optional extra hours on an RTX 5090 (TP1, published [S mdx:109]) to measure the cross-platform delta. Never H100 (not listed [S mdx:14-17]); SM90 uses Marlin with fake-quantised activations [S refsrc inkling2_marlin_sm90.py; inkling2_experts_sm90.py]. Manifest: SM version, driver, image digest (lmsysorg/sglang:inkling-2-mini or PR build ffc106df), launch flags, MoE backend, whether prefill chunks exceeded 4096 (controller tree changes [S inkling2_loop.py:220]). Dumps: 16 prompts × {17, 1025, 8193, 9000}. E1 (T ≠ 3) is not anchorable.
- Settle nibble order, MXFP8 scale layout, conv dtype, BOS, ATT pass-index question.
- Apply refmath v1.1 errata.
- **Exit:** S-ref vs dumps per-site within the pre-set tolerances; X-vs-S drift reported; plausible FineWeb PPL; T = 1..5 NLL reported on X.

**M1b (7–10): cspec + ix-cemu.** ~2–3 weeks.
- golden/cspec/ops.toml; generator → cspec.h, cspec.rs; ix-cemu full model layer-streamed, multithreaded, every C-mode op incl. D1 polynomials, FTZ per NP1, bf16 RNE.
- **Exit:** ix-cemu runs Base end-to-end at a few hundred tok/s teacher-forced [E, unknown until built]; ix-cemu vs Python X within a sane band on 4K tokens.

**M2 (10–11): reference science, band, eval baseline, Lean v0.**
- C-vs-X band measured (ix-cemu vs X): top-1, KL, per-visit routing-flip rate → sets the M3 "within band" check.
- Overnight on Base: F4 (with s_ρ), F5/F6, F7, F8, logit lens; replaces the M0.5 provisional numbers with anchored ones.
- L5 eval baseline on Python X (and ix-cemu if fast enough).
- Lean: S1, S2, S3, D1, exact-ℝ D2/D3. Timebox rule (§5.2).
- **Exit:** first anchored research report with the noise floor applied and s_ρ distributions shown.

**M3a (12–17): decode-only C-mode engine, B=1.**
- Handwritten kernels including cspec.h; all sites materialised; T configurable; GPU sampling unfused. Early-M3 probes P2, P4, P5, P6, P17, P18, NP3, NP4.
- **Exit:** L2 bitwise vs ix-cemu for every non-mma kernel; end-to-end decode bitwise vs ix-cemu at L ∈ {17, 1025, 8193, 9000}; C-vs-X inside the M2 band.
- **Kill/pivot:** if end-to-end decode is not bitwise to ix-cemu (or, failing that, within the M2 band at KL parity) by week 16, demote bitwise-across-plans to the nightly tier and ship the tolerance-based contract for M3b/M4, recorded in ASSUMPTIONS.md.

**M3b (18–22): prefill, batch twins, L1, capture/replay.**
- Prefill (mma or scalar-tree per P18), twins M=2..8, capture store, replay log, per-op diffs.
- **Exit:** L1 self-bitwise (pre-commit small grid; nightly full PL1-constrained grid) across batch, plan, hooks; prefill ≥ 0.3k tok/s (interp plan).

**M4 (23–25): Goodfire on engine (Base) + determinism contract + Tier-0 Lean.**
- Decomposition reducer, lenses (logit, tuned KL with ridge init, coda), H4 cone patching, P18 ladder applied, OS fingerprint, L0b structure diff, L5 evals on engine, P14/P15.
- Lean: D4, D5, D6 (restated), H1–H4 over HookIR, Q1/Q2 Lean proofs.
- **Exit:** §8.8 table reproduced on Base; prefill-captured == decode-captured (bitwise, or documented ladder outcome); Tier-0 sorry-free (or timebox record).

**M5 (26–30): fast decode + FAST.**
- G1–G7 chain ≤ 390 groups; twins to 8; precoded graphs; binary archives; FAST repack with KL + L5 gate; P3, P8, P9, P12, P13, P16.
- **Exit:** C-mode ≥ G4 formula target at 2K, bitwise equal to the interp plan; FAST ≥ its formula target with gate passing; production PSO hash gate in CI; cold ≤ 30 s.

**M6 (31–35): extensions wave 1 + gated instruct.** E1–E7 on Base; instruct GF repro if the week-2 cosine gate or D5 says so. **Exit:** report with a causal test per GF correlational claim.

**M7 (36–39): fast prefill, patching, long context.**
- Grouped MoE GEMM; prefill attention in A1 form; CoW clean/corrupt batching; H5 state snapshots; prefix snapshots; resumable jobs; Metal JVP kernels if MLX gradient probes failed.
- **Exit:** prefill ≥ 0.8k tok/s at 4K in C-mode, bit-equal to interp plan (or labelled per ladder); patch sweep **12 visits × 33 positions × 100 docs in ≤ 15 min**, and full 48 × 33 × 100 in ≤ 45 min [E: Σ_t(33−t)·Σ_v(48−v)/48 ≈ 561 × 24.5 ≈ 13.7K token-forwards per doc with snapshots ≈ 1.4M total ≈ 23 min at 1k tok/s]; one 128K and one 512K run complete and resume after interruption with no watchdog kills.

**M8 (40–42): planner + autotune.** PL1 proved (RAM + SSD); replanning; tune.db; cost model. **Exit:** cost model ±10%; chosen plan within 10% of grid-best; plan switches bit-neutral at 128K.

**M9 (43–49): ITL S0 → S1.** K1 VCs for every kernel, then S1 with K2, K3, A1, R1–R3; ITL Bits checked against ix-cemu; H1–H3 re-proved for ITL. **Exit:** ≥ 3 families within 10% and bit-equal, else kill rule.

**M10 (50–53): host proofs + Anneal.** Scope set by the M1 spike: ix-core-scalar receipts (v1) for S1, S2, unpack; ix-core-v2 via Anneal v2 or Verus/Kani; aarch64 exhaustive cross-checks; Tier-2 host theorems. **Exit:** receipts committed, or switch documented.

**M11 (54–56, optional): spec decode.** P14-gated suffix decoding; DSpark α on Base after resolving the window convention; Gumbel repro mode; CI spec-on == spec-off. **Exit:** ≥ 1.15× where enabled, else off.

**M12 (open):** E8–E19, Tier-B/C gradients, Tier 2/3 theorems, megakernel, 4-bit FAST, optional full-size Lean Float64 spec validation.

**Totals [E]:**

| Point | When |
|---|---|
| Provisional results (MLX + weight-only F5/F6, cosines) | ~week 2–4 |
| Anchored reference results | ~week 11 |
| Engine Goodfire reproduction (Base) | ~week 25 |
| Fast decode | ~week 30 |
| Through host proofs (M10) | ~week 53 |

---

## 12. Risks and kill criteria

| # | Risk | Kill / pivot |
|---|---|---|
| R1 | Wrong oracle (dequant, sconv indexing, τ, sinks, ClipS double rounding, backend-specific W4A4) | S profile + pinned backend; CUDA day in M1 with a pre-built dump harness. If S-ref misses dump tolerances 2 weeks after dumps arrive, stop kernel work. If rental impossible, anchor to mlx-lm (only if it loads Base) and label "anchored to mlx". |
| R2 | Prefill = decode infeasible (P18) | §8.4 ladder; if scalar-tree prefill < 0.3k tok/s, relax to "within measured tolerance", stated per manifest. |
| R3 | ITL scope creep | §4.1 kill rule; ITL never gates M0–M8 (ix-cemu is the oracle). |
| R4 | C-mode cost (fast math off, polynomials, fixed trees) | P17 pivot (> 10% microbench → decide D1 in M3). If C-mode < 0.75× FAST-without-requant end-to-end, keep C for research, FAST for generation. |
| R5 | Anneal immaturity (Stage 0; issues #27, #33 open) | M1 spike: no receipt in 5 working days → Verus/Kani for v2 code, aarch64 exhaustive checks for scalar code. Anneal never gates M0–M9. |
| R6 | Barrier cost on M4 > 5.6 µs | P7 > 8 µs → redundant-prologue fusion and ICB replay earlier; megakernel into M8 (subject to P19). |
| R7 | FAST fails the gate | partial-int8 ladder; if all fail, ship C-mode and rely on spec decode beyond L*. |
| R8 | Base ≠ GF's model | Not a kill; Base results reported as new; instruct gated. |
| R9 | Capture/SSD bandwidth or space | Streaming reducers default; < 2 GB/s sustained (P11) → online-only lens training; disk ledger refuses over-quota jobs. |
| R10 | Thermals, other agents, display | Paired interleaved benches, n ≥ 5, ≥ 3 SE; refuse tuning commits under load; battery/Low Power/display state tagged. Tuning never changes bits (R2). |
| R11 | Memory pressure | PL1 constrains plans and test grids; golden/ix-cemu co-resident only at short ctx; never raise wired limit without approval. |
| R12 | Lean toolchain skew | lean/spec pinned to FloatLib's exact toolchain and mathlib rev; lean/anneal on Anneal's toolchain; shared integer defs duplicated and cross-checked by #eval; no upgrades while FloatLib is pinned. |
| R13 | Proof backlog | Tier ladder; M2 timebox; Tier 0 never dropped but may be delayed to M4 with research proceeding. |
| R14 | No speed edge over mlx-lm/Strata | Acceptable within 2× of the best port; interp goal stands. |
| R15 (new) | M3 overrun (largest milestone) | M3a/M3b split; week-16 pivot to tolerance contract; L1 full grid nightly only. |
| R16 (new) | GPU watchdog / interactivity kills | P19 caps; resumable chunks; display asleep for long jobs; megakernel requires zero kills. |
| R17 (new) | OS/driver updates break bitwise replay | Contract key incl. OS/compiler; boot fingerprint; store metallib + MSL per run; recommend pausing updates during campaigns (D14). |
| R18 (new) | Spec model transcribed wrong (proved theorem about the wrong model) | L0b structure diff vs ix-model and golden; optional full-size Float64 validation vs dumps. |
| R19 (new) | Forking-paths conclusions | PREREG.md before Base runs; alternatives only as robustness. |

---

## 13. Open decisions for the user

| # | Decision | Default |
|---|---|---|
| D1 | C-mode transcendentals | cspec polynomials (bit-reproducible on CPU in ix-cemu); decided at P17 in M3 if cost > 10%. Alternative: precise:: intrinsics with an envelope (loses CPU bit-exactness for those ops). |
| D2 | Prefill = decode strictness if P18 fails | §8.4 ladder |
| D3 | bf16 vs half prefill MMA inputs if bf16 MMA is emulated (P4) | stay bf16 unless half is ≥ 1.5×; a half path needs its own cspec definition |
| D4 | Rent CUDA GPU for ~1 day: B200 primary (TP1, unpublished recipe), RTX PRO 6000 TP1 fallback, optional RTX 5090 hours | Yes; needs the user's account and budget; no personal data in job metadata |
| D5 | Download instruct (~20 GB [E]) | Only for the week-2 cosine report by default (can stream tensors); full A/B only if the cosine gate fires or the user wants exact GF parity |
| D6 | Extensions wave 1 (M6) before fast prefill (M7) | Yes; swap if speed matters more |
| D7 | Anneal VM: local x86_64 emulation vs small cloud VM | local first; cloud if the spike shows emulation is unusably slow |
| D8 | sudo for powermetrics; raising iogpu.wired_limit_mb | No |
| D9 | GF data truncation (method unknown) | first 33 tokens + full-doc variant |
| D10 | Lean pin | leanprover/lean4:v4.37.0 + mathlib rev b19a33db (FloatLib's manifest); Mathlib v4.37.1 rejected (conflicts) |
| D11 | Licences: FloatLib MIT, VeriTile MIT, AIRLean Apache-2.0, Anneal BSD-2-Clause OR Apache-2.0 OR MIT [S https://github.com/google/anneal README License], TensorLean Apache-2.0, Hesper Apache-2.0, VerifiedGPU MIT, TorchLean MIT [S GitHub licence API]; TileCert unknown; LePallas has no public repo (arXiv 2612.14168 only), licence unknown | MIT/Apache only |
| D12 | Contribute M4 Max / macOS 26.5.2 profile to AIRLean | Yes, in M9 |
| D13 (new) | Delete original safetensors after hash-verified repack | Yes (re-downloadable by commit SHA) |
| D14 (new) | Pause automatic macOS updates during research campaigns | Recommended; user's call; this plan never changes it |
| D15 (new) | Dictionary-learning disk quota (E17–E19) | 100 GB cap |

---

## 14. Sources

**Checkpoint and reference implementation:**
- **HF-B:** huggingface.co/thinkingmachines/Inkling-2-Mini-Base (config.json, safetensors index, header). Local: /private/tmp/claude-501/s/418748911588/scratchpad/hfcfg/, /private/tmp/claude-501/s/418748911588/scratchpad/specdecode/hdr.json
- **HF-I:** huggingface.co/thinkingmachines/Inkling-2-Mini (config.json with mtp_config).
- **SGLang PR sgl-project/sglang#51926 @ ffc106df9d1c59cc5e950f26fb728d363344e635.** Local: /private/tmp/claude-501/s/418748911588/scratchpad/refsrc/ (flattened paths, e.g. python__sglang__srt__models__inkling2.py) and /private/tmp/claude-501/s/418748911588/scratchpad/goodfire/sglk/.

| Short | File |
|---|---|
| M | srt/models/inkling2.py (refsrc copy; window rule at :542) |
| CFG | srt/configs/inkling2.py |
| AR | inkling_common/inkling2_attn_res.py |
| ARK | kernels/ops/attention/inkling2_attn_res.py |
| LP | inkling_common/inkling2_loop.py |
| LK | kernels/ops/elementwise/inkling2_loop.py (split rule :220, :227) |
| ATT | inkling_common/inkling2_attn.py |
| MOE | inkling_common/inkling2_moe.py (mega-MoE act_scale :404-406) |
| LIN | kernels/ops/gemm/inkling2_linear.py (uses_k_groups :234-250) |
| MARLIN | kernels/ops/gemm/inkling2_marlin_sm90.py; kernels/ops/moe/inkling2_experts_sm90.py |
| RQ | jit/csrc/inkling2/routed_quant.cuh (+ _sm120) |
| mdx | /private/tmp/claude-501/s/418748911588/scratchpad/sgl/Inkling-2-Mini.mdx (:14-17 platforms, :89 varloop gsm8k, :93 TP4, :109 TP1) |

- **refmath:** /private/tmp/claude-501/s/418748911588/scratchpad/plan/refmath.md (v1; v1.1 errata in §2).

**Interpretability:** GF https://www.goodfire.com/research/interpreting-inkling-2-mini (text at /private/tmp/claude-501/s/418748911588/scratchpad/goodfire/page.txt); NDIF http://ndif.us/looped-lens-challenge; tuned lens arXiv 2303.08112; nnsight arXiv 2407.14561; pyvene arXiv 2403.07809; AtP* arXiv 2403.00745; Thinking Machines "Defeating Nondeterminism in LLM Inference".

**Verification tools:**
- Anneal: https://github.com/google/anneal @ 694bbfac; local /private/tmp/claude-501/s/418748911588/scratchpad/anneal-src/anneal/ (docs/alpha.md incl. :9-25, :33-35, :132, :209, :210; docs/semantics/PROFILE_CARD.md; trusted/rustc-capture/src/lib.rs:723-725; trusted/lean/lean-toolchain; theory/Anneal/Float/MlFormats.lean; docs/extending/aeneas-interop-bridge.md).
- FloatLib: github.com/lean-dojo/FloatLib (lean-toolchain v4.37.0; lake-manifest mathlib b19a33db, checked via gh api 2026-12-21), arXiv 2609.19352. Others (READMEs at /private/tmp/claude-501/s/418748911588/scratchpad/leangpu/): TorchLean arXiv 2602.22631; VeriTile github.com/VeriInfra-Lab/VeriTile, arXiv 2612.23724; TensorLean arXiv 2612.05654; LePallas arXiv 2612.14168; cuda-oxide github.com/NVIDIA/cuda-rust; VerifiedGPU bkase/verified-gpu; TileCert; AIRLean github.com/qwopqwop200/AIRLean; Hesper; Flean; lean-hardware-float; LeanCert. Verus, Kani, Aeneas cited from prior knowledge, not re-fetched.

**Metal and prior ports** (/private/tmp/claude-501/s/418748911588/scratchpad/metal/): mlx-lm PRs #2061, #2086 (open/unmerged; M4 Max 39.3 tok/s, 933 tok/s prefill, 497/505 top-1 vs FP32 [SR]); mlx device.cpp:1153-1170, fp_quantized.h:338-343, allocator.cpp; llama.cpp PRs #32777, #32808, #32947, #33773, #32695, #34150, ggml-metal-device.m; Strata tune_readme.md (M3 Max, 651 groups × 5.6 µs [SR]); MSL spec PDF (math-mode/contraction pragma names unverified); slang-rhi PR #963.

**Speculative decoding:** arXiv 2211.17192; 2302.01318; SuffixDecoding 2411.04975; vLLM study 2601.11580; MoE spec cost 2610.34440, 2610.38981; DFlash 2602.06036; "Lossless Illusion" alphaxiv 2610; Apple-silicon spec study 2607.17283.

**Other systems lessons:** CompCert/Csmith (PLDI 2011), seL4 (SOSP 2009), Fiat-Crypto (S&P 2019), HACL* (CCS 2017).

**This machine:** sysctl, toolchain versions, /Users/umang/AGENTS.md (shared machine; rg not grep/find).

---

## 15. Judge-issue coverage map (from v1, still valid)

| v1 flaw / gap | Where now |
|---|---|
| T21 false | Q1/Q2 scoped to code × scale |
| Decomposition rounding | D2/D4 exact-ℝ + measured s_ρ + B4a (Tier 1) + B4 |
| Boundary MoE read | D3 |
| Alias bug | indexing note, §8.1 |
| 7,216 vs 8,600 | §6.2 |
| Three-stream fan-out | §6.2 |
| 4 groups/visit impossible | §6.3 |
| Short-prompt TTFT | §7.3 (corrected again) |
| Prefill vs decode | §8.4, P18, A1 chunk-partial form |
| Two C-mode builds | one cspec |
| τ-elide in F semantics | R3 in Bits |
| Bitwise vs precise:: | D1 |
| mma padding | P6 + ladder |
| Unfused overhead | §8.3 |
| Weak decode target | G4 formula + aspiration |
| FAST priority | M5 |
| Unsourced F9 ordering | removed |
| "T runs without errors" | NLL + L5 per T |
| CUDA anchor last resort | M1, with harness + pinned arch |
| Too many lanes | serialized §11 |
| Spec decode before evidence | P14-gated M11 |
| Early value | M0.5 + week-2 weight-only science |
| PSO explosion | §6.7 |
| MTL4 bindings, Lean ramp, tokenizer, FineWeb, golden memory, theorem cut ladder, ATT read, fp contraction, FTZ, spec↔checkpoint, revision pins, ports loading Base, debug throughput, gradients, long-ctx prefill, sconv taps, pass-major, resume, noise floor | M0, §5.2, §5.4, §8.8, §7.1, §5.2 A4, P17c, §4.4, CUDA day + L0b, manifest, M0, §8.3, §8.7, §7.4, D8/E9, §7.2, §8.5, §8.8 |

---

## 16. Red-team dispositions

Issues numbered 1–41 in red-team order. Accepted in full unless marked; duplicates merged.

| # | Issue (short) | Disposition | Where |
|---|---|---|---|
| 1 | Lean/Mathlib/FloatLib pin conflict | Accepted; verified FloatLib pins v4.37.0 / mathlib b19a33db via gh api today | §3, §4.5, §10, D10, R12 |
| 2 | H3 F-axioms false (−0, Inf) | Accepted; laws are typeclass hypotheses restricted to finite / non-−0, proved in Bits; −0 canonicalised; Inf/NaN guard | §4.4, §5.2 H3, §5.5 |
| 3 | D6 ranges false after τ and rounding | Accepted | §5.2 D6, §5.4 L4 |
| 4 | Anchor compares W4A16 vs W4A4; arch unpinned | Accepted; profile S pinned to backend; X-vs-S reported | §2 modes, §1 G1, M1 |
| 5 | C-vs-X fixed targets unjustified | Accepted; band measured in M2; M3 gate bitwise to ix-cemu | §1 G1, M2, M3a |
| 6 | H5 needs per-(pos, visit) state; M7 sweep infeasible | Accepted; state snapshots; exit relaxed (12-visit ≤ 15 min, 48-visit ≤ 45 min) | §5.2 H5, §8.1, M7 |
| 7 | L1 64K × B16 over budget; B16 without twins | Accepted; grid PL1-constrained; B ≤ 8 everywhere | §1 non-goals, §5.4 L1, §6.5 |
| 8 | F5/F6 cost 1000× off | Accepted; 1.7 TFLOP, per-layer dequant, streaming top-k | §8.8 |
| 9, 26, 37 | TTFT "Eight" vs four; barrier term; P18 dependence | Accepted (merged) | §7.3 |
| 10 | 1024 K-groups not SGLang parity | Accepted; refmath v1.1 errata; C-mode choice; K=4608 = 4×1024+512 | §2, §6.5 |
| 11 | Attention prefill=decode needs chunk-partial form | Accepted; A1 restated, absolute-aligned chunks | §5.2 A1, §6.3, §8.4 |
| 12 | DSPARK window − 1 rule | Accepted; verified inkling2.py:542 | §7.6, §2 unknowns |
| 13 | F32→BF16 exactness claim doesn't apply | Accepted; queries stay F32 | §6.4 |
| 14 | Anneal Profile v1 refuses projections | Accepted; verified alpha.md:210; crate split; no_std+alloc smoke in spike | §5.3 |
| 15 | E1/E7 memory vs T | Partially accepted: KV/slots as functions of T applied. Rejected "local rings 40 → 16 (2.5×)": there are 20 local physical layers (prelude 5, core 10, coda 5), so share-cache gives 40 → 20 (2×) | §0 indexing, §7.1, E1, E7 |
| 16, 29 | ITL Bits oracle needed in M3 (dependency inversion) | Accepted (merged); cspec + ix-cemu in M1b; H1–H3 over HookIR in M4 | §2, §4.1, §5.4 L2, M1b |
| 17 | Python profile C cannot be bitwise | Accepted; Python = X/X32/S; C lives in ix-cemu (2–3 weeks budgeted) | §2, §3, M1b |
| 18 | First value too late; mlx port exists | Accepted; M0.5 with 3-day kill | §11 M0.5 |
| 19, 30 | CUDA day GPU/arch choice and harness | Accepted (merged): B200 primary; RTX PRO 6000 TP1 fallback (published recipe); optional RTX 5090; never H100; harness built and dry-run before rental | M1, D4 |
| 20 | D4 near-tautological | Accepted; honest wording; B4a promoted to Tier 1; s_ρ in every F4 figure | §0, §5.2 D4/B4a, §8.8 |
| 21 | Lean in M2 overloaded | Accepted; re-tiered; Q1/Q2 table checks gate M1; toy #eval dropped in favour of L0b + optional full-size F64; week-11 timebox (shifted from week 10 by the new calendar) | §5.2, §11 |
| 22 | Anneal first contact week 47 | Accepted; spike weeks 3–4 | §5.3, M1 |
| 23 | Perf targets without basis | Accepted; G4 formulas + P17 pivot | §1 G4 |
| 24 | M3 too big, no kill | Accepted; M3a/M3b, week-16 pivot; small pre-commit grid | §11, R15 |
| 25 | Base + instruct doubles work | Accepted; Base exit; instruct gated; cosine week 2 | §1 G3, §8.8, M6 |
| 27 | S2 R=1024 claim / off by one | Accepted; parametric R_min with tightness; decode-only rings 1024 | §5.2 S2, §7.1 |
| 28 | M0 probe overload | Accepted; ranked; harness reuses ix-metal | §9.2, M0 |
| 31 | FD-JVP in bf16; MLX autodiff memory | Accepted; X32 plan; MLX probes in M0.5; Metal JVP fallback | §2, §8.7 |
| 32 | Watchdog / display contention | Accepted; P19, cmdbuf caps, caffeinate, display state | §7.2, §6.6, §9.2 |
| 33 | OS/driver drift vs bitwise | Accepted; contract key, fingerprint, stored metallib/MSL | §1 G2, §8.4, R17 |
| 34 | Dictionary learning, per-head writers | Accepted; E17–E19, o_attn.heads, D9 | §5.2, §8.1, §8.9 |
| 35 | No capability evals | Accepted; L5 harness; mdx:89 varloop reference (verified) | §5.4 L5, §7.5, E1 |
| 36 | Spec↔implementation link | Accepted; L0b structure diff; optional full-size F64 | §5.4 L0b, R18 |
| 38 | L_out for base models | Accepted | §7.3 |
| 39 | SME/Accelerate for reference | Accepted as probe P9b; whether torch underuses SME is unknown | §9.2 |
| 40 | Forking paths in GF repro | Accepted; PREREG.md | §8.8, R19 |
| 41 | Disk budget | Accepted; disk ledger, quotas, D13 | §7.1, PL1, D13, D15 |
