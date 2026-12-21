# Inkling-2-Mini-Base on one M4 Max: master plan v1

**Date:** 2026-12-21. **Status:** this is a plan; nothing has been built yet.

**How it was made.** It is synthesized from three proposals (speed-first, proof-first, interp-first), three judge reviews, and the research briefs. The base is the interp-first proposal, which the feasibility and performance judges both picked. Grafted onto it:
- the proof-first plan's numerics, oracle anchoring and exactness theorems;
- the speed-first plan's byte budget, decode chain, GPU sampling and FAST mode.

Every flaw the judges raised is fixed in place, and every "missing everywhere" item is covered. §15 maps each one to the section that handles it.

**Labels:**

| Label | Meaning |
|---|---|
| **[M]** | Measured on this machine, or parsed from the checkpoint header or config |
| **[S]** | Stated by a cited source (spec, code, paper) |
| **[SR]** | A third party's self-reported benchmark |
| **[E]** | My estimate |
| unknown | Unknown |

Source keys are listed in §14.

**Indexing used everywhere in this document:**
- **Layers** are 0-indexed code layers, L0..L23. Goodfire's "layer N" is L(N−1).
- **Passes** are 0-indexed, p ∈ {0,1,2}. Goodfire's "loop t" is p = t−1.
- **Visit** of (ℓ, p):
  - prelude ℓ<6: v = ℓ
  - core: v = 6 + 12p + (ℓ−6)
  - coda: v = 6 + 12T + (ℓ−18)
  - So there are 12+12T visits, which is 48 at T=3.
- **Worked example:** GF "layer 13, loop 2" is L12.p1, which is visit 6+12+6 = 24. GF "layer 18" is L17, a *global* layer.
- Whether GF's d2027 is 0- or 1-indexed is unknown, so every d2027 experiment reports both coordinate 2026 and coordinate 2027.

---

## 0. Thesis

Build a microscope that is also fast, not a fast server with hooks added afterwards.

**One canonical numeric semantics (C-mode).** It is written in Lean, implemented in Metal and emulated in Python. It fixes every rounding point, every reduction tree and every transcendental. As a result:
- teacher-forced captures, generated tokens, batched runs and re-planned runs are bitwise identical, or the engine states in its manifest exactly why not;
- every value the model computes has a name, and can be captured or patched at zero cost when unused;
- every runs replays bitwise;
- every decomposition number the engine reports comes with a Lean theorem saying the parts sum to the whole, including an explicit rounding-residual term.

**Speed comes from the same artifact.** It is produced by bit-preserving fusion, a header-measured byte budget, about 365 barrier groups per token, and GPU-resident sampling. Model-changing speedups live in a separately named, KL-gated FAST mode that never feeds research results silently.

**What is proved, and where.**
- Lean carries the algebra: the decomposition, pass isolation, online softmax, ring/slot index math, dequant exactness, hook erasure and the dependency cone.
- Anneal is an experimental lane for one integer-only Rust crate. It can only verify x86_64-linux scalar code today.
- Everything float-and-GPU is differentially tested against a layer-streamed fp32 reference. That reference is itself anchored to one rented-CUDA day running real SGLang on the Base checkpoint.

**Order of delivery.** Research value arrives first, from the reference at about week 9 [E]. Engine-based Goodfire reproduction arrives at about week 23 [E], fast decode at about week 28 [E], and the DSL and host proofs after that.

---

## 1. Goals and non-goals

### Goals, with exit metrics (targets are [E] until the M0 probes land)

**G1. Faithful.**
- C-mode top-1 ≥ 99.5% and mean KL < 1e-3 against the fp32 reference at L ∈ {17, 1025, 8193, 9000}.
- The reference itself matches the SGLang CUDA dumps at top-1 ≥ 99% and mean KL < 1e-2 over 4K tokens.

**G2. Debuggable and deterministic.** The same pack hash, PSO hash set, prompt, seed and intervention term give identical logits, KV bytes and conv-state bytes across:
- batch composition;
- plan switches;
- hooks off vs taps vs identity-subst;
- prefill vs decode. This last one depends on probe P18; see §8.4.

**G3. Goodfire reproduction and extension on Base (and on instruct for an A/B).**
- F4, F5, F6, F7, F8, the gap analysis and F9 (logit, tuned and coda lens) reproduced qualitatively.
- Causal tests of each correlational claim (§8.8).

**G4. Fast.**

| Mode | Decode | Prefill |
|---|---|---|
| C-mode | ≥ 60 tok/s at 2K ctx, batch 1 | ≥ 0.8k tok/s at 4K |
| FAST | ≥ 95 tok/s at 2K; ≥ 50 tok/s at 128K | — |
| Interp plan, unfused | — | ≥ 0.3k tok/s (teacher-forced capture) |

TTFT ≤ 80 ms for a 32-token prompt. All targets are [E]. The baseline to beat is mlx-lm PR #2086 on an M4 Max 40-core: 39.3 tok/s decode and 933 tok/s prefill at 4K [SR].

**G5. Length-aware.** The plan is a pure function of (L_in, expected L_out, B, L_ctx, thermal state, capture mode). It re-plans at the thresholds in §7.3, and plan switches never change bits in C-mode.

**G6. Verified where it matters.** The Tier-0 theorems (§5.2) have no sorry. Integer VCs are closed automatically for every generated kernel. The ix-core host crate has Anneal receipts, or a documented Verus/Kani fallback.

**G7. Own kernel language.** A Lean-hosted tile DSL ("ITL") with ℝ, bit-exact and rounding-model semantics. It emits MSL for at least 3 kernel families, within 10% of handwritten speed.

### Non-goals (v1)
- Vision tower. It is 0.637 GB on disk [M header] and is not loaded.
- Multi-machine, CUDA and server-scale batching; B ≤ 16 only.
- A verified MSL compiler.
- Bit-modeling of simdgroup_matrix.
- End-to-end float error bounds over 48 visits. These are vacuous because routing is discontinuous [S leangpu §3.5].
- Spec decode as a default feature.
- Training anything except lenses, probes and, optionally, a draft head.
- Raising iogpu.wired_limit_mb or using sudo without explicit user approval.

---

## 2. Model math summary

The full bit-level spec is refmath v1: `/private/tmp/claude-501/s/418748911588/scratchpad/plan/refmath.md`. Its equations E1, A1–A6, L1–L28, Q1–Q6, X1–X6 and O1–O4 are the canonical reference.

The SGLang sources it was derived from are at ffc106df, under `/private/tmp/claude-501/s/418748911588/scratchpad/refsrc/` and `.../goodfire/sglk/`.

**Do not use** `/private/tmp/claude-501/s/418748911588/scratchpad/sgl/inkling2.py`. It is corrupted: the config file and the model file were concatenated and cut off at line 368 [M].

### Shape facts [S HF-B config, M header]
- 24 physical layers. Layers 6..17 are looped T=3 times, giving 48 visits.
- hidden H=2304; 24 query heads, 8 KV heads, head dim 128.
- Global layers are {5,11,17,23}; the rest use SWA with a 1024 window.
- There is **no RoPE**. Position enters only through:
  - the relative bias for δ<1024;
  - the causal short convs;
  - the global-layer τ_t = 1 + 0.1·ln max((pos+1)/8192, 1) [S refmath L9].
- MoE: 128 experts, top-8, sigmoid gate plus bias, renormalised ×8, softcaps 4 (gate) and 25 (up).
  - Experts are NVFP4 in L0–19 and MXFP8 in L20–23.
- Final logits: 30·tanh(z/30), with vocab ≥ 200058 masked out.
- There is no MTP/DSpark head in Base [S HF-B].

### Residual structure [S AR, M, LP, LK]
**State.** The state is (𝔅, P): a list of stored bf16 blocks plus a bf16 running partial. A layer is a block boundary when ℓ mod 6 = 0, i.e. ℓ ∈ {0, 6, 12, 18}. At a boundary, P is appended to 𝔅, then P ← bf(A+F). Otherwise P ← bf(P+A+F).

**AttnRes.** Each depth-wise read computes AR(S; q) = Σ_n π_n r_n S_n, where:
- r_n = rsqrt(mean S_n² + 1e-6);
- π = softmax_n(⟨S_n, q⟩ · H^-½ · r_n), in fp32.

**Readers.** There are 56 depth-wise readers [S GF; AR:56-62]:
- local attention input: 1 query each;
- global attention input: 3 queries each (Q, K, V);
- MoE input: 1 query per layer;
- output: 1 query.

**MoE read, two cases** (both needed for the decomposition):
- Non-boundary: AR over 𝔅 ∪ [P + A]. A is an unrounded fp32 addend on the last source.
- Boundary (L0, L6, L12, L18): AR over 𝔅 ++ [P, A]. A is a separate source with its own r [S refmath L20; AR:133-158].

**Loop.**
- The prelude runs once.
- Each pass p restarts from (𝔅=[x0], P=B1).
- For p ≥ 1 there is a bank (B2^(p−1), B3^(p−1)). Each stream λ ∈ {Q, K, V, MoE} reads its own message m_λ = AR(bank; row λ of the cross-pass queries).
- Controller, per stream:
  - h = bf(down · [bf(rms d); bf(rms m)]), computed with 1024-wide K groups summed in order;
  - x′ = (1 − tanh(F h))⊙d + tanh(G h)⊙m [S LK:137-183].
- Local layers in passes p ≥ 1 fan their single depth-wise x out into **three** streams, each with its own message and controller, and normalise each separately with the shared attn_norm [S M:122-133].
- The coda runs once, on the pass-(T−1) state.

**Per-visit state.** Every visit has its own KV slot and its own 4 conv states (k, v, attn, mlp). The slot is:
- ℓ if p = 0;
- 24 + 12(p−1) + (ℓ−6) otherwise [S CFG:194-209].

Messages are recomputed for every token and are not cross-token state.

### Numeric modes (decided up front; each run records its mode in the manifest)

| Mode | Weights | Activations, transcendentals | Use |
|---|---|---|---|
| **X (exact)** | dequantised exactly | fp32/fp64, no bf16 rounding | reference only, CPU; theorems over ℝ |
| **C (canonical, default)** | NVFP4/MXFP8 dequantised exactly into half/bf16 inner loop (Thm Q1/Q2) | bf16 storage at refmath's rounding points; f32 accumulation over fixed reduction trees; exact rsqrt; DSL-emitted +/×/fma polynomial transcendentals (decision D1, §13) | engine default for all research and generation |
| **S (SGLang-quant)** | same | adds refmath Q2/Q5/X2 activation quantisation ("fouroversix" NVFP4, MXFP8 per-32) inside the expert kernels | parity with SGLang's W4A4; extension E14 |
| **FAST** | int8 (or 4-bit) trunk and head, fp8 global KV past L*, fast math allowed per kernel | — | generation only; KL-gated (§7.5); never feeds interp results unless labelled |

C-mode deliberately differs from SGLang, which uses .approx rsqrt in decode and has different double-rounding points in prefill vs decode [S refmath §8]. Whether training matched the X, C or S math is unknown [S refmath §9].

### Unknowns M1 must settle
These are settled with the CUDA dump and the checkpoint scans:
- NVFP4 nibble order (low nibble = even k is only inferred);
- whether the MXFP8 scales repeat across 32 rows;
- conv-state dtype;
- the 'rnn_hidden' DSpark form (only needed for spec decode);
- BOS handling for Base;
- full ATT behaviour, i.e. whether any pass index enters the attention module (needed for theorem A4).

---

## 3. Architecture

```
researcher: Python notebook / CLI
   |  inkling.trace(...) builds an intervention TERM (canonical s-expr + hash); no callbacks in compiled plans
   v
ix-py (PyO3)  ----  ix-serve (optional local RPC, Garcon-style)  ----  ix-jobs (sharded, resumable capture jobs)
   |
   v
ix-plan:  (term, L_in, L_out, B, L_ctx, capture budget, thermal, mode) -> Plan{plan_id}
   |        uses ix-core (integer: slot maps, ring idx, paging, budget arithmetic)   <-- Lean model + Anneal/Verus lane
   v
ix-model: visit graph (12+12T visits), site table, plan table (emitted by Lean: lake exe emit-plan)
   |
   v
ix-kernels: one .metallib + MTLBinaryArchive
   ^   kernels/*.metal  (handwritten; authoritative until a generated twin is bit-equal and >= as fast)
   ^   generated/*.metal + *.vc.lean + *.meta.json   <-- ITL tile DSL (Lean)  <-- Spec.Model (Lean, written in ITL L1)
   v
ix-metal: objc2-metal, MTL4 queue if bindings allow (else Metal 3), residency set + heartbeat,
          precoded token graphs, GPU-side sampling, typestate buffer lifetimes
   |
ix-weights: safetensors -> validate (ix-core) -> 16KB-aligned pack + per-tensor sha256 + dequant views
ix-trace:   capture rings (shared storage) -> writer thread (pwrite, F_NOCACHE) -> run store; GPU reducers; replay log
   v
M4 Max GPU (40 cores, 64 GB unified)

off the hot path:
  golden/   ref/inkling2_ref.py (torch CPU, layer-streamed; profiles X and C)  -> dumps in capture format
            anchor: one rented CUDA day running SGLang ffc106df on Base (per-site dumps)
            sanity: mlx-lm PR #2086, llama.cpp GGUF (only if they load Base; checked in M0)
  lean/spec    (Lean v4.37.x, Mathlib v4.37.1, FloatLib)  theorems, ITL, emit-plan, inkling-ref(Float64, toy only)
  lean/anneal  (Lean v4.35.0, no Mathlib)                  ix-core specs/proofs; receipts from x86_64 Linux VM
  bench/ probe/  machine.json history, tune.db, tuned.lock
```

**Rules:**
- The hot path is Metal kernels plus the token graph encoded by ix-metal. Lean, Anneal, the golden reference and the capture writer never sit on it. The capture writer runs on an E-core thread and only in debug plans.
- The 48-visit structure is data emitted from the Lean spec. Rust never re-derives model structure.
- Debug features are different plans, never runtime branches (§8.3).

---

## 4. The tile DSL ("ITL")

### 4.1 Staging (this addresses the scope-creep and double-writing flaws)
- **S0, from M9.** ITL generates only the index, layout and schedule skeletons, plus integer VCs, for kernels whose inner bodies stay handwritten. This catches out-of-bounds and race bugs cheaply, the cuda-oxide pattern [S leangpu §1.1].
- **S1.** ITL generates three full families where variants multiply:
  - expert GEMV/GEMM × {nvfp4, mxfp8} × M-twins;
  - dense GEMV × {bf16, i8} × M-twins;
  - split-KV attention × {local, global}.
  A generated kernel replaces a handwritten one only when it is bit-equal and at least as fast.
- **Kill rule.** If S1 kernels are more than 15% slower than handwritten six weeks into M9, freeze ITL at S0 and record the decision in ASSUMPTIONS.md.

Handwritten kernels are written once, in M3 and M5. ITL never blocks the research.

### 4.2 L1, the algebra IR (pure, shape-indexed)

```
dtype ::= f32 | f16 | bf16 | e4m3 | e2m1 | ue8m0 | u8 | i32
Expr  ::= input | const
        | map ScalarFn e*        -- + - * fma max min exp tanh sigmoid rsqrt log softcap(c) clipS(θ) round(dtype)
        | reduce Monoid ax RTree e          -- reduction tree is PART of the term
        | contract axes accDtype RTree e e  -- GEMV/GEMM
        | fold StateMonoid ax RTree e       -- online softmax (m,l,acc) incl. sink seed; depth softmax
        | gather idx e | segsum idx e       -- MoE combine in slot order; no scatter-add, no float atomics
        | topk k tiebreak e                 -- ties -> lower index
        | dequant BlockFmt codes scales outer
        | conv1d_causal taps idxConv e state  -- idxConv ∈ {static_last_is_current, dynamic_row0_is_current}
        | reshape | transpose | slice | concat
        | tap SiteId e | subst SiteId Expr e
```

- round(dtype) is explicit, so double rounding is visible in the term. Examples: ClipS with τ, and NVFP4 w13 on SM120 [S refmath L10, Q3].
- The fan-out of the three-stream Q/K/V input is explicit: the packed projection is contract over three row-blocks, each with its own input vector (§6.2).

### 4.3 L2, the schedule IR
- Structure: grid → threadgroup → simdgroup(32) → lane, with tile_loop, stage (threadgroup buffer plus layout map), phase/barrier, simd_reduce (fixed butterfly) and mma8x8 (opaque).
- Index maps are affine or GF(2)-linear, so VCs fall to omega or bv_decide (the TileCert and cuda-oxide patterns [S leangpu]).
- A schedule template is parametric in (TM, TN, TK, SG, SPLIT). The autotuner only instantiates templates whose per-element RTree is fixed by (reduction length, static config).

### 4.4 Semantics: one denotation, four scalar instances
1. **ℝ (Mathlib).** The spec channel. RTree is irrelevant here.
2. **Rnd u.** A relation: (x∘y)(1+δ) with |δ| ≤ u_op. Transcendentals get k_op·u. It carries an **FTZ flag** and an overflow side condition. The FTZ flag is set by probe NP1, so the model is FTZ-aware.
3. **Bits** (FloatLib F32/F16/BF16, also parameterised by FTZ). Executable. This is the per-kernel golden.
4. **Uninterpreted deterministic F.** Used for the hook, erasure and invariance theorems.

mma8x8 is uninterpreted in instances 3 and 4. In instance 2 it carries an envelope assumption (A-MMA). Every assumption is listed in ASSUMPTIONS.md and checked by a #print_axioms audit.

### 4.5 Codegen and compile
- **Printer.** Tile.EmitMSL is a total printer (about 1.5k LOC [E]) to an MSL subset with explicit casts, explicit fma() and no templates. Tile.ParseMSL comes with the theorem parse ∘ print = some.
- **Compile mode.** Compile with fast math off (MTLCompileOptions mathMode = safe).
- **Contraction.** It is unconfirmed whether safe mode also stops the compiler from contracting a·b+c into an fma. Probe P17c compiles a·b+c and checks the bits against fma(a,b,c) and against separate rounding. If contraction still occurs:
  - use #pragma METAL fp contract(off), if it exists. This is unverified; check the MSL spec PDF.
  - otherwise emit the products through a volatile/as_type barrier idiom and measure its cost.
- **Transcendentals.** In C-mode they are ITL's own polynomial/Newton sequences of + × fma, which are reproducible bitwise on the CPU (decision D1). Range reduction is chosen so that ln(1) = 0 and tanh(0) = 0 exactly; theorem R3 needs this.
- **Outputs.** Each kernel also emits a .meta.json (bytes, FLOPs, RTree hash, buffers, threadgroup size) that feeds the cost model and per-visit rooflines.
- **Toolchain.** Lean v4.37.x to match FloatLib and TorchLean [S leangpu]. Mathlib tag v4.37.1 exists [S buildplan]. FloatLib and Mathlib tag compatibility is unknown and is checked in M0.

---

## 5. Verification plan

### 5.1 Proof boundary

| Layer | Treatment |
|---|---|
| Proved in Lean | model algebra over ℝ; decomposition with explicit rounding residuals; pass isolation; index, slot and ring math; dequant exactness; hook laws; dependency cone; online softmax; planner budget; integer kernel VCs |
| Bounds and runtime certificates | per-op float error (Rnd); routing margins; clip margins; decomposition residual magnitude |
| Tested (differential ladder, §5.4) | Metal kernels, the printer beyond round-trip, Apple compiler and driver, mma8x8, FFI, mmap, tokenizer, the Python reference |
| Anneal (experimental) | ix-core integer functions on x86_64-linux |

### 5.2 Theorems, by tier

Cut from the bottom when the schedule is under pressure. Tier 3 goes first, then Tier 2.

#### Tier 0: research-bearing and must have (M2 and M4)

**D1 attnres_linear.** For any sources S_n with r_n > 0, AR(S; q) = Σ_n c_n S_n with c_n = π_n r_n and Σ_n π_n = 1. Proof: unfold, then Finset.sum algebra.

**D2 block_sum_with_rounding.** Under the schedule semantics, every stored block B_i equals Σ_{w ∈ block i} o_w + Σ_{k ∈ block i} ρ_k exactly over ℝ:
- o_w is the post-sconv sublayer output;
- each ρ_k is the rounding residual of one bf16 partial update: ρ_k = bf(P+A+F) − (P + A + F), taken in exact arithmetic over the engine's actual stored operands;
- the boundary rule (append P, then restart P = A + F) is included.

Proof: induction over the layer list with [S AR:160-180] as the definition. This fixes a judge flaw: Σ o_w alone does not equal the stored block in float.

**D3 mlp_read_cases.** The MoE-input AttnRes decomposes over writers in both cases:
- non-boundary: the addend A shares P's r_P;
- boundary layers L0, L6, L12, L18: A is a separate source with its own r_A.

**D4 goodfire_decomp.** For every reader stream s at every visit (including the per-stream fan-out in passes ≥ 1), x′_s = Σ_w c_w + c_ρ, where:
- current-pass writers, including v0 and the prelude's v1, have c_w = κ⊙α_{i(w)} r_{i(w)} o_w;
- previous-pass writers have c_w = γ⊙β_{i(w)} r^[p−1]_{i(w)} o_w;
- c_ρ collects the D2 residuals routed through the same coefficients, plus the AR and controller cast residuals.

If x′_s ≠ 0, then Σ_w s_w + s_ρ = 1 with s = ⟨c, x′⟩/‖x′‖². In pass 0, κ ≡ 1 and γ ≡ 0. Proof: D1 twice, D2, distributivity of ⊙, and Finset.sum_div. The engine therefore reports a "rounding" writer whose share is measured, not hidden.

**D5 pass_isolation (any T ≥ 1).** The state entering pass p's first layer is the prelude output. Pass p depends on earlier passes only through bank(p−1) and the pass-p KV and conv slots of earlier tokens. It never reads bank(p−2).

**D6 ranges.**
- κ ∈ (0,2); γ ∈ (−1,1); Σπ = 1.
- ‖ClipS(x)‖ ≤ θ.
- Per-head ‖v̂‖² < 128.
- |30·tanh(z/30)| < 30.
- |act| ≤ 4·25·γ_k with Σγ = 8, so |act| ≤ 800 per element-sum bound [S MOE:405].
- τ ≥ 1.

**S1 visit_bijection and cache_slot_bijection.** For every T, (ℓ, p) ↦ visit and (ℓ, p) ↦ slot are bijections onto Fin(12+12T). At T=3 they agree with [S CFG:194-209]. Proof: decide for T ≤ 8, omega in general.

**S2 ring_no_future_leak.**
- With ring size R ≥ 1024 + C + k_max, chunk C and the write-chunk-then-attend schedule, every query i reads exactly the positions j ∈ [max(0, i−1023), i], with their correct contents.
- With R = 1024 the statement is false, and the Lean counterexample is the Strata bug [SR tune "ring overwrite"]. Proof: omega.

**S3 chunked_conv_eq.** Chunked sconv with a 3-row carried state equals the unchunked causal conv, for both index conventions: static weights have the last tap as the current token, while static_w row 0 is the current token [S refmath L7/L8].

**Q1 nvfp4_blockprod_exact.** For every E2M1 code c and every finite E4M3 scale s, e2m1(c)·e4m3(s) is exactly representable in fp16 and in bf16. The product has at most 6 significant bits and lies in [2^-10, 2688] ∪ {0}.
- The per-expert factor amax/2688 is **not** exact (2688 = 2^7·21), so it is applied once, in fp32, in the epilogue. Its rounding is a ledgered point of C-mode.
- This corrects proposal 3's false T21.
- Proof: decide or float_decide over the 16×256 table.

**Q2 mxfp8_exact_given_range.** x·2^(e−127) is exact in f32 whenever it is normal, and exact in fp16 iff e ∈ R16. A checkpoint certificate, produced by scanning every scale, lists which layers satisfy R16. The same scan answers whether scales repeat across 32 rows.

**H1 tap_transparent.** Inserting taps leaves every non-tap output unchanged.

**H2 erase.** erase(H(P)) = P syntactically for every hook set H. CI checks this on dispatch lists and PSO hashes.

**H3 subst_id and SAE delta identity.** subst s ← s is the identity. The splice s + (D(clamp E s) − D(E s)) is bitwise s when nothing is clamped. This rests on two ledgered F-axioms: fsub a a = +0, and fadd x (+0) = x for non-NaN x.

**H4 dependency_cone.** A change at (pos t, visit v) cannot affect any site at pos < t, or at (pos t, visit < v). Proof: causal attention, causal K=4 sconv, per-token AttnRes, and messages flowing forward in visit order.

**H5 cone_patch_correct.** Recomputing only the H4 cone from a forked clean prefix gives the same result as a full re-run.

#### Tier 1: speed-by-proof and determinism (M5–M9)

**A1 online_softmax_with_sink.** For any ordered partition of the keys into chunks, the (m, l, acc) fold seeded with (z, 1, 0) equals softmax over keys ∪ {sink: logit z, value 0}, times V. That in turn equals o ⊙ σ(lse − z) [S refmath L17]. It is instantiated four times: local SWA with relative bias, global with τ, depth-wise AttnRes, and the head logsumexp. No reusable prior Lean lemma exists [S leangpu §1.4].

**A2 rel_bias_window.** The bias applies iff 0 ≤ i−j < 1024. Local keys always use it. Proof: omega.

**R1 reduce_order_irrel and split_k_eq.** Both hold over any commutative monoid.

**R2 schedule_and_batch_invariance.** In F semantics: two schedules with the same per-element reduction tree give bitwise-equal outputs, given race freedom (K1) and two ledgered hypotheses:
- A-SIMD: simd_sum order is deterministic for width 32;
- A-MMA: mma8x8 output row r depends only on row r of A. Probe P18 checks this.

Corollaries:
- batch composition, the occupancy-chosen split count and plan switches are bit-neutral;
- prefill equals decode **iff** both use the same per-element trees (§8.4).

**R3 tau_elide.** If pos+1 ≤ 8192, then max((pos+1)/8192, 1) = 1 exactly. ITL's log gives ln(1) = 0 exactly, so τ = 1 and bf(bf(y)·1) = bf(y). Therefore dropping τ is bitwise exact. This is proved in the Bits instance, not in F semantics (that fixes a judge flaw).

**K1 per-kernel integer VCs.** In-bounds loads and stores, disjoint writes within each phase, uniform barriers and bijective layouts. Generated automatically and closed by omega or bv_decide. The build fails on any open goal.

**K2 fusion_preserves_rounding.** P-fuse preserves the sequence and dtype of every round point, so the fused result is bitwise equal.

**K3 printer_roundtrip.** parse(print k) = some k.

**RT1 routing_margin.** If sel₍₈₎ − sel₍₉₎ > 2ε_sel, then the float top-8 equals the exact top-8. The margin is emitted as a debug tensor.

**C3 bf16_to_fp16.**
- The conversion is exact for |x| ∈ [2^-14, 65504] ∪ {0}, with error ≤ 2^-25 below 2^-14.
- With D6, fp16 KV for clipped k̂ and normed v̂ never overflows.
- Applying the same rule to bf16 *activations* fed to simdgroup_half8x8 is not covered. Activations therefore stay bf16 in MMA unless P4 shows bf16 MMA is emulated; that is decision D3.

**PL1 plan_total_fits.** plan(·) is total, and its KV + scratch + capture + weights ≤ the budget. The ring holds ≥ 1024 + C + k_max rows.

#### Tier 2: valuable, deferrable (M9–M10)

- **B4 decomp_float_residual (Rnd).** ‖c_ρ‖ ≤ ε(u, n_w)·Σ‖c_w‖. This turns the runtime check on |s_ρ| into a stated bound instead of a guessed tolerance.
- **Rnd bounds** for GEMV at a fixed tree, RMSN, online softmax and softcap.
- **K4 template_refines (L2 ≡ L1).** For the three S1 families first: VerifiedGPU-style phase disjointness plus sequentialisation, parametric in tile sizes.
- **D7 dla_linear.** With α, β, κ, γ, every r and the final-norm rstd frozen, the pre-softcap logits are affine in {o_w, ρ}.
- **D8 sconv_tap_split.** For static convs, each o_w splits exactly into 4 token-tap components plus a rounding term. For the dynamic k/v convs on global layers, the same holds with the per-token taps frozen. This makes cross-token flow inside o_w visible (extension E9).
- **A4 no_pass_index and A5 general_T.** No layer function takes p except through the bank, KV slot and conv slot, and forward T is defined for every T ≥ 1. A4 is stated only after the full inkling2_attn.py has been read.
- **Host:**
  - F3 alloc invariants (no double owner, refcount equals the number of holders, free ∪ used = all, CoW fork);
  - capture_offsets (16 KB-aligned, in bounds, non-overlapping);
  - restore_replay (rebuilding rings and conv states from the eviction log equals the live state);
  - E2/F4 rollback after accepting j of k drafted tokens.

#### Tier 3: only if time allows
- SD1–SD4: speculative-decoding losslessness (Mathlib PMF over Fin V, including p = q with no division by zero), k-chain, greedy equality, and Gumbel-coupled path equality.
- Megakernel liveness.
- PL2 no-flap.
- Q4 int8 requant bound for FAST.

### 5.3 Anneal

**What it can do today.** Anneal at 694bbfac is Stage 0 alpha [S anneal docs/alpha.md:9-25]:
- Profile v1 covers scalar integer code only.
- Profile v2 adds slices and refs but has no aliasing model and no locked correspondence [S PROFILE_CARD].
- Floats are refused (alpha.md:209).
- It requires zero dependencies (alpha.md:33-35).
- The only target is x86_64-unknown-linux-gnu (rustc-capture/src/lib.rs:723-725).
- Its sandbox is Linux-only, and setup needs Nix.

**Target crate.** ix-core: #![no_std], zero dependencies, integers only, no closures, explicit monomorphisation, panic=abort, and manual len-indexed stacks (Profile v2 has no Vec::pop). Its functions:
- visit_of and cache_slot (S1);
- ring index and sizing (S2);
- NVFP4 nibble and E4M3/E8M0 bit-unpack to code indices;
- safetensors validate(file_len, entries): ranges in bounds and non-overlapping, size = ∏shape·width;
- the page allocator (F3);
- planner budget arithmetic in fixed point (PL1);
- capture offsets.

**Where it runs.** An x86_64 Linux VM: UTM/QEMU locally, or a small cloud VM (decision D7). Receipts are committed under rust/crates/ix-core/receipts/.

**Assurance gap.** The receipts describe an x86_64 build, not the aarch64-darwin binary that ships. To close the gap, every ix-core function over a small domain is checked **exhaustively on aarch64** against the Lean model's #eval output:
- Fin 48 visits;
- ring positions mod (1024 + C + k_max) for every C in the plan grid;
- all 256 byte codes.

**Fallbacks.** Verus for the allocator and slot map, Kani for the JSON header parser. Kill criterion: see R5.

### 5.4 What is tested: the differential ladder (each level gates the next)

**L0 structural.** erase(plan_debug) == plan_prod on dispatch lists and PSO hashes. CI also asserts that the production PSO hash set does not change when hook code changes.

**L1 self-bitwise.** About 200 prompts × L ∈ {1, 1K, 8K, 64K} × B ∈ {1, 4, 16}. SHA-256 of logits, KV and conv state must match across hooks off, taps on all sites, and identity-subst on all sites. Also:
- 1000 identical reruns;
- forced re-plans at every bucket boundary;
- prefill-captured vs decode-captured (gated by P18).

**L2 per kernel.**
- The GPU result must equal the ITL Bits denotation, evaluated on the CPU, bitwise, for every non-mma kernel. Inputs are random and adversarial: values at the clip thresholds 22.63 and 8.0, softcap saturation, router ties, denormals (to expose FTZ), and NaN/Inf.
- mma kernels must fall within the A-MMA envelope.

**L3 golden, per visit.** The reference is golden/ in profile C for the bitwise per-op comparison and profile X for drift.
- Teacher-forced local error per visit.
- Free-running drift.
- Routing-aware diff: on a top-8 flip, re-run with subst topk_ids ← ref and report the flip rate per visit.
- KL and top-1.
- FineWeb perplexity. Use about 7.6 [SR llama.cpp #32695] as a smoke test only; comparability is unknown.

**L4 online invariants (debug plans).**
- Σα = 1; κ, γ ranges; |act| bound.
- |s_ρ| ≤ B4 bound, or ≤ a measured p99.9 until B4 is proved.
- NaN sentinels.
- Routing margin.

**Tokenizer parity.** The Rust tokenizers crate on tokenizer.json must produce token IDs identical to Python HF tokenizers and to the tiktoken model on 10K FineWeb docs plus special tokens. BOS behaviour is pinned once M0 reads the tokenizer config; it is unknown today.

### 5.5 TCB and assumption ledger (TRUST.md and ASSUMPTIONS.md)

**TCB:**
- the Lean kernel;
- FloatLib definitions;
- the MSL printer, narrowed by K3;
- Apple's Metal compiler and driver;
- mma8x8 rounding;
- Rust unsafe FFI and mmap;
- the Python reference, which is anchored by the CUDA dumps;
- the C shim used by the Lean toy oracle.

**Ledgered assumptions** (a failed probe fails the C-mode build):

| ID | Assumption | Probe |
|---|---|---|
| A-FTZ | GPU fp32 denormal behaviour | NP1 |
| A-SIMD | simd_sum determinism | NP2 |
| A-ULP | precise:: ULP; only relevant if D1 picks intrinsics | NP3 |
| A-RNE | bf16 conversion rounds to nearest even | NP4 |
| A-CONTRACT | no implicit fma contraction | P17c |
| A-MMA | mma8x8 row independence and determinism | P18 |
| A-NIBBLE | NVFP4 nibble order | CUDA dump |
| A-PRINTER | printer correctness | — |
| A-F | the two F-axioms behind H3 | — |

---

## 6. Kernels per op on the M4 Max, with rooflines

**Platform facts:**
- There are no GPU neural accelerators on M4. llama.cpp enables its tensor API only for MTLGPUFamilyApple10 [S ggml-metal-device.m ~1130], and MLX gates NAX on gen ≥ 17 [S mlx device.cpp:1153-1170]. Every GEMM is simdgroup_matrix 8×8.
- Bandwidth: 546 GB/s [S Apple spec]; 480 GB/s achievable [E, to be measured by P1].
- FP16 peak ~16 TFLOPS [E; the clock is unknown].
- Barrier cost: 5.6 µs per group on M3 Max [SR tune]; unknown on M4.

### 6.1 Decode byte budget per token (header-parsed [M], times [E] at 480 GB/s)

| Item | Per visit | Per token | Notes |
|---|---|---|---|
| Dense, local core visit with controllers | 59.1 MB | — | wq 14.16 + gate_attn 14.16 + wo 14.16 + wk 4.72 + wv 4.72 + wr 1.77 + router 0.59 + 4 controllers × 1.18 [M hdr] |
| Dense, visits without controllers | 54.4 MB | — | prelude, coda and pass-0 core visits |
| Dense total | — | ≈2.72 GB | 24 × 54.4 + 24 × 59.1 [M-derived] |
| Experts NVFP4, top-8 | 35.8 MB | 44 visits → 1.58 GB | 4.48 MB per expert [M hdr] |
| Experts MXFP8, top-8 | 65.7 MB | 4 visits → 0.26 GB | Total 1.84 GB, matching Strata's ~1.84 GB [SR] |
| Unembed, BF16 | — | 0.92 GB | 200,058 real rows; skip padding to 201,024 |
| Local rings past 1K ctx | 4 MB | 40 visits → 0.16 GB | read every token |
| Global KV | 4 KB × L | 32 KB × L | 8 global visits × 8 heads × 128 × 2 × 2 B [M-derived] |

| Trunk | Bytes/token, short ctx | Bandwidth floor | + 365 groups × 5 µs [E] | Tok/s [E] |
|---|---|---|---|---|
| C-mode BF16 | 5.64 GB | 11.8 ms | 13.6 ms | ~74 |
| FAST int8 trunk + head | 3.82 GB | 8.0 ms | 9.8 ms | ~102 |
| FAST 4-bit (KL-gated) | ~3.0 GB | 6.3 ms | 8.1 ms | ~123 |

- The crossover where global KV bytes equal weight bytes is L* ≈ 175K for BF16 and ≈120K for int8 [E].
- The brief's figures of "1.7–2 GB/token, crossover ~60K" count experts only and are wrong for this checkpoint.
- At 128K context the token reads +4.2 GB, giving ~22 ms in C-mode (~45 tok/s) and ~17 ms in FAST (~58 tok/s) [E].

### 6.2 The three-stream fan-out (fixes a flaw every proposal shared)

The rows read their inputs as follows:

| Rows | Input |
|---|---|
| wq, wr, gate_attn, attn_sink_proj | ξ_q |
| wk (and k weight_proj) | ξ_k |
| wv (and v weight_proj) | ξ_v |

In pass 0 of a local layer, ξ_q = ξ_k = ξ_v. In global layers, and in local layers at p ≥ 1, they are three distinct normalised vectors.

So the packed [8,600 × 2304] matrix (3072+3072+1024+1024+384+24 rows; the "7,216" in proposal 1 was an arithmetic slip) is still **read once**. Each row-block takes its own input vector, so **weight bytes do not change**. What does change is 3 RMSNorms, 3–4 controllers, and 3 input vectors kept in threadgroup memory instead of 1.

The cost model charges controllers 4 × 1.18 MB plus one extra barrier (down→up) on looped visits with p ≥ 1, not an M=3 GEMV.

### 6.3 Decode chain per visit (M = 1, with M = 2..8 twins on the same RTrees)

```
G1 attnres_in   : finish depth-mix for attn readers (scores prefetched by previous G7 epilogue); if p>=1: message AR over bank
                  for 3 streams + controller DOWN (4608->64, 1024-wide groups in order)        [one dispatch]
G2 qkvrgz       : prologue: controller UP+blend (p>=1), RMSN per stream; body: packed GEMV 8600x2304 (+weight_proj rows)
                  epilogue: k/v sconv (static|dynamic) + state shift, q/k/rel ClipS, tau (L>8192 only; R3), v head-RMS,
                  KV write (ring|page)
G3 attn_partials: per (kv-group, 256-key chunk) online softmax seeded at sink, rel-bias in-kernel (never dense kq_b)
G4 attn_out     : left-fold merge of chunk partials in chunk order, sigma(g)*sigma(lse-z), wo GEMV, attn_sconv;
                  epilogue: dot(A, mlp_query_l) and RMS partials for G5
G5 moe_in       : MoE depth-mix (non-boundary addend | boundary separate source), controller (p>=1, own DOWN->UP needs
                  the G5a/G5b split), mlp_norm, router GEMV, sigmoid+bias top-8 (ties lower id), renorm x8
G6 w13          : 8 experts x 2304 interleaved rows, NVFP4/MXFP8 decode (code x scale exact in half, Q1),
                  amax/2688 and gamma_k in epilogue, softcapped SwiGLU (sigma of uncapped gate)
G7 w2_epi       : 8 x [2304x1152] GEMV, fixed slot-order sum, mlp_sconv, partial/block update;
                  epilogue: AttnRes score partials of the new source for every future reader (Strata "score one group
                  earlier")
```

**Budget [E]:**
- 7 groups on visits with p = 0 or outside the core, which is 24 visits.
- 8–9 groups on looped visits with p ≥ 1, because of the controller down→up barriers. That is 24 visits.
- Plus head and sampling (3).
- Total ≈ 360–390 groups per token, against Strata's measured 651 [SR].

**Stretch target ≤ 250 groups.** Compute G1's depth-mix redundantly inside G2's prologue. This is ≤ 5 × 2304 fp32 per threadgroup and is SLC-resident only if P3 confirms it. Also emit router logits as a split-K side output of G4. Megakernel: §6.6.

### 6.4 Kernels per op ([E] at 480 GB/s, 10 TFLOPS effective, short ctx)

| Op | Decode kernel | Bytes/visit | Decode time | Prefill kernel | Notes |
|---|---|---|---|---|---|
| embed + embed_norm | embed_gather_norm | 4.6 KB | latency | same, rows | Fused with the first AttnRes init |
| Depth AttnRes (56 readers) | inside G1/G5/G7, out_mix | ≤ 23 KB src + 9 KB q | latency (barrier) | attnres_rows | Strata: per-(state, query) split +4.6%, early scoring +2.7% [SR] |
| Messages + controllers (p ≥ 1) | G1/G2/G5 | 4.7 MB | ~10 µs | ctrl_rows | BF16 weights; F32→BF16 conversion is byte-exact [SR tune] |
| Packed q/k/v/r/gate/sink | G2 | 39.6 MB BF16 / 19.8 MB int8 | 83 / 41 µs | gemm_sgm 64×64 | One simdgroup per row (Strata +0.9%) |
| k/v sconv, clips, τ, v-norm, KV write | G2 epilogue | small | — | sconv_chunk (halo 3) + clip | Ring = 1024 + C + k_max (S2) |
| Local attention (40 visits) | G3/G4 | 4 MB | 8.5 µs | attn_prefill_local, 32–64q × 16–32k | Relative bias for every key in the window |
| Global attention (8 visits) | G3/G4 split over 256-key chunks | 4 KB·L | 8.5 µs @1K; 0.27 ms @32K; 1.09 ms @128K | attn_prefill_global | Partitions only group chunks, so bit-neutral |
| wo + gate + attn_sconv | G4 | 14.2 MB | 30 µs | gemm | |
| Router | G5 | 0.59 MB | 1.2 µs | gemm + topk_rows | Margin emitted as a debug tensor |
| Experts NVFP4 | G6/G7 | 35.8 MB | 75 µs | moe_permute (stable integer sort by (expert, token)) + moe_grouped_nvfp4 (dequant a 64-wide K-slice to threadgroup memory, E4M3 256-entry table) + moe_unpermute_sum (gather, slot order) | Do not micro-tune decode dequant: Strata measured −10% [SR] |
| Experts MXFP8 (4 visits) | G6/G7 | 65.7 MB | 137 µs | same | |
| Head | final_mix_norm_unembed + sample_fused | 0.92 GB / 0.46 GB int8 | 1.9 / 0.96 ms | same | Logits are never written in production |
| Sampling | sample_fused: softcap → mask ≥ 200058 → T → top-k/p → Philox(seed, seq, pos) → token buffer read by the next embed_gather | — | — | — | No CPU round trip; CPU checks EOS 199999 and stop strings one token behind and discards overshoot |

**Prefill [E].**
- About 9.6 GFLOP per token: 2 × (27.2M dense + 63.7M expert) × 48 + 2 × 0.46B head.
- At 10 TFLOPS effective that is ≈ 1.0–1.1k tok/s.
- The compute/bandwidth crossover is at chunk C ≈ 70–100. A chunk of ≥ 64 tokens reads nearly all experts, ≈ 29 GB per chunk.
- So C ∈ {512, 1024, 2048}.
- At 128K context, global attention prefill is about 0.8 PFLOP, ~80 s at 10 TFLOPS. At 512K it is about 16× that, ~21 min [E]. See §7.4.

**Debug-only PSOs:**
- tap/epilogue variants;
- attn_probs_recompute, for chosen heads and positions;
- decomp_share_reduce, with an optional 4-tap axis (D8);
- lens_unembed_M48, which reads the unembed once for 48 lens sites;
- stats_reduce;
- fd_jvp_pair (§8.7).

### 6.5 Kernel rules
- No float atomics anywhere. Integer atomics are allowed only for bucket counts, followed by a stable sort.
- Every reduction tree is fixed by (reduction length, static config):
  - GEMV/GEMM: 1024-wide K groups summed in order, as SGLang LK does;
  - attention: 256-key chunks folded left in order;
  - MoE combine: slot order.
- Fast math is off. Explicit fma() is used where wanted, and P17c checks that nothing is contracted implicitly.
- C-mode KV is BF16. fp16 KV is allowed only behind C3 plus an L1 bitwise check of the attention output. In practice it changes bits through the QK dot, so it is effectively FAST-only unless defined as canonical.
- Batch twins M = 2..8 use the M = 1 tree, which gives batch invariance (Strata's M_INVARIANT; it measured +30% at 2 slots [SR]).

### 6.6 Megakernel (P3 priority, experimental)
- A persistent kernel would remove about 1.5 ms of barriers per token [E].
- Metal gives no forward-progress guarantee.
- Build it only after M8. Ship only if it is ≥ 8% faster with zero hangs over 10^6 tokens. Its liveness theorem is Tier 3.

### 6.7 PSO and variant explosion [E]
- Count: about 25 kernel families × 2 dtypes × 4 M-twins × about 3 debug variants is roughly 600 PSOs. Split counts, L and chunk indices are runtime arguments, never function constants.
- At 50–200 ms per compile that is 0.5–2 min cold [E]. Mitigations:
  - an MTLBinaryArchive keyed by metallib hash;
  - production and debug archives built ahead of time in build.rs;
  - precoded token graphs created lazily per (plan, B), with an LRU.
- Exit check in M5: cold start ≤ 30 s, warm ≤ 2 s.

---

## 7. Runtime

### 7.1 Memory and KV tiers

**Budget.** The wired budget is about 48 GB, assuming the default 75% cap [E]. M0 measures recommendedMaxWorkingSetSize.

| Resident item | Size | Label |
|---|---|---|
| Text weights | 18.9 GB (19.53 GB file minus 0.64 GB vision) | M hdr |
| FAST additions | +0.7 GB int8 trunk, +0.46 GB int8 head; the BF16 dense copy leaves residency in FAST | E |
| Local rings | 40 × (1024 + C + k_max) × 4 KB per sequence; 0.48 GB at C = 2048 | E |
| Conv state | ≈ 1.83 MiB per sequence (bf16 assumed) | E |
| Global KV | 32 KB per token BF16; 16 GiB at Base's 524,288 max | S HF-B; M-derived |
| Scratch | ~1–2 GB | E |
| Capture rings | 256 MB default | E |

- About 26 GB remains for KV, roughly 800K tokens of BF16 global KV [E]. A full 512K sequence fits.
- Pages: global KV in 16 KB pages, with copy-on-write refcounts for fork and patching. Local state is rings.
- Residency: one MTLResidencySet holding all weights, with a heartbeat requestResidency (the ggml pattern [S]) and a prefault at load.

**Weight pack.**
- ix-weights validates the header (through ix-core), then repacks into a 16 KB-aligned pack so newBufferWithBytesNoCopy works.
- Layout: experts are expert-major with w13 rows kept interleaved. Scales are interleaved per 128 B line if P2 favours it.
- Per-tensor sha256 values go into pack.manifest, together with:
  - the HF repo commit SHA of Base (and of instruct when downloaded);
  - the SGLang SHA (ffc106df).
- maxBufferLength is unknown; split into views if needed.

**SSD tier.** Use it only for prefix-cache snapshots and capture stores, never for weights or experts.
- A snapshot is a contiguous 16 KB-aligned file holding global KV plus the rings and conv states of all 48 visits.
- At 100K context it restores in ≈ 0.6 s at 6 GB/s, against ≈ 80–100 s to re-prefill [E]. P11 measures the SSD.

**Co-residency.**
- The golden reference peaks at ≈ 8 GB: one layer's fp32 experts (4.1 GB) plus activations [E].
- It may run alongside the engine only for short-context teacher-forced comparisons. Long comparisons go through dumps (mmap vs mmap).
- Golden runs and benchmarks never run at the same time.

### 7.2 Scheduler
- **Single process.** The GPU command stream is precoded per (plan, B). Host-side jobs are assigned as follows:

| Host job | Core |
|---|---|
| Tokenizer (streams into prefill chunks) | P-core |
| Stop-check, capture writer, suffix-tree drafter | E-core |

- **Decode.** One command buffer per token. The first chunk is committed early (Strata +2.5–3.3% [SR]). P7e decides between ICB replay and argument-table replay.
- **Batching.** Admission is continuous for B ≤ 16. Interpretability clean/corrupted pairs and lens virtual sequences share prefix KV pages.
- **Pass-major scheduling across passes is not pursued.** One layer's dense weights (59 MB) plus experts exceed the likely SLC (~48 MB, a secondary source) across the 11 intervening visits. P3 confirms or reopens this.
- **Capture batching.** Docs are packed into prefill chunks, so expert reads amortise across docs.

### 7.3 Length-aware planner (ix-plan; Lean spec Host/Planner.lean)

Plan contents:

```
Plan = { phase prefill|decode, chunk C, M-twin, trunk fmt, global KV dtype, split-chunk grouping P(L),
         local ring = 1024 + C + k_max, spec {off|suffix(k)|dspark(k)}, capture mode, mode C|S|FAST, T, plan_id }
```

**Cost model** (§9.3). The planner minimises predicted T_pre(L_in) + Σ_{t<L_out} T_tok(L_in+t) + T_capture, subject to:
- PL1, the memory budget;
- capture bytes/s ≤ BW_ssd;
- in C-mode, only plans whose per-element trees are identical (R2).

**Corrected short-prompt TTFT** (this fixes proposal 1's error). Any step with M tokens pulls U(M) experts per visit, where U(n) = 128·(1 − (120/128)^n) under uniform routing [E]. Weight bytes per step are about 2.7 + 0.92 + U(M)·0.23 GB, since 44 × 4.48 MB + 4 × 8.2 MB ≈ 0.23 GB per unit of U.
- Eight M=8 decode-twin steps cost about 15 GB each, so a 32-token prompt done in 4 steps is ≈ 60 GB ≈ 125 ms [E].
- One forward over all 32 tokens costs U(32) = 112, giving ≈ 29 GB ≈ 60 ms [E].
- Rule: **always run one forward over the whole prompt.** For M ≤ 8, use the GEMV-twin kernels; for M > 8, use the MMA kernels.
- TTFT target for 32 tokens: ≤ 80 ms [E].

**Plan grid** (all choices [E], tuned by M8):

| Regime | Choice |
|---|---|
| L_in ≤ 8 | One M-twin pass |
| 8 < L_in ≤ 4K | One chunk, C = bucket(L_in) |
| L_in > 4K | Chunks of 2048; bigger chunks while the machine is cool, smaller once η_th drops |
| Decode L < 1024 | Rings filling; local cost grows |
| Decode 1K..L* | Weight-bound; global attention grouped as P(L) = ceil(L/256) chunks in √2 buckets |
| Decode > L* | KV-bound; FAST may switch global KV to fp8 (KL-gated); spec decode becomes attractive |
| B = 2..8 | Multi-row twins; throughput B/T_tok(B) with U(B) expert growth; no spec decode at B > 2 |
| Teacher-forced capture | Prefill-only plans, docs packed into chunks, capture throughput capped at BW_ssd |

**Re-plan triggers:**
- L crosses 1024 (SWA saturates);
- L crosses 8192 (τ goes live; R3 makes the switch bit-exact);
- the chunk-group bucket changes;
- L crosses L*;
- thermalState changes;
- capture mode changes;
- every 128 tokens for the spec-decode EWMA.

Hysteresis is ±5–10%. Plan switches are bit-neutral in C-mode by R2. PSOs are pre-created for every reachable plan.

### 7.4 Long context (128K–512K)
- Prefill at 512K is about 21 min [E]. Consequences:
  - persistent prefix snapshots on SSD;
  - research prompts structured so a long shared prefix is prefilled once and forked by CoW;
  - resumable chunked prefill (job checkpoints every N chunks);
  - thermal-aware chunk pacing from P12.
- Decode at 512K reads 16 GiB of KV per token, so it is KV-bound at about 3–4 tok/s in C-mode [E]. FAST with fp8 global KV is about 2× faster.

### 7.5 FAST mode
- **Gate.** Mean KL(C ‖ FAST) < 5e-3 nats/token and top-1 ≥ 98.5% on a pinned 1M-token FineWeb slice. These thresholds are choices, recalibrated after M1.
- **Fallback ladder:**
  1. int8 on wq, gate_attn and wo only. These three 14.16 MB matrices are about 1.0 GB of the 1.36 GB of trunk savings [E].
  2. Full int8 trunk.
  3. int8 head.
  4. 4-bit trunk.
- Fast math is enabled per kernel, measured by P18.
- FAST results never enter interpretability results unless they are labelled.

### 7.6 Speculative decoding for Base (default off)

**Why the upside is bounded.** The verify cost is r(n, L) = f_a + f_e·U(n)/8, where f_e = expert-byte share.
- Short context in C-mode: f_e ≈ 0.33, so r(4) ≈ 1.87 under uniform routing [E].
- In FAST, f_e ≈ 0.48, which is worse.
- At 128K, KV is shared across the n drafts, so r(4) ≈ 1.5 [E].
- Expected gain: about 1.2–1.6× in a good regime [E].

Build order, each step gated on measurements:
1. **Measure first.** U_emp(n) per visit from routing traces (P14), and α for each source.
2. **SuffixDecoding / prompt lookup** [S arXiv 2411.04975].
   - Speculate only when P_match·E(k) > r(k+1) − 1.
   - Never pad unfilled slots. SGLang over-emitted token 0 about 11× when it did [S "Lossless Illusion"].
   - Draw a fresh uniform per position; vLLM had a reuse bug here [S same].
3. **Instruct DSpark head on Base.** The 635.8 MB mtp.safetensors reads features at visits [5, 23, 41, 48] [S HF-I mtp_config].
   - Measure α on Base; this doubles as a probe of Base↔instruct representation drift.
   - Strata found DSpark *slower* at T=1 on M3 Max with Instruct, at 17–19% acceptance [SR]. The prior is pessimistic.
   - The rnn_hidden form is unknown; fetch it before porting.
4. **Pass-1 + coda self-draft.** Research only. Its α comes free from the coda lens. Worthwhile only if α > 0.9.

**Rollback:**
- truncate global KV;
- ring holds 1024 + C + k_max entries (S2);
- conv state kept per drafted position and selected at the accept index;
- messages need no rollback.

**Modes:**
- standard rejection sampling;
- a repro mode, argmax(log p + Gumbel(seed, pos)), whose output equals non-speculative sampling path for path.

CI check: spec-on output equals spec-off output bitwise in greedy mode and in Gumbel mode (this depends on R2).

**Kill criterion.** If the gain is < 1.15× at L ≤ 8K on the target text mix, keep it off below L*.

---

## 8. Interpretability and debug layer

### 8.1 Site model
- **Address:** (run, seq, pos, visit ∈ [0, 12+12T), layer L, pass p, sub ∈ {attn_res, loop, attn, moe, block, out}, stream ∈ {Q, K, V, MoE, out}, name).
- **Alias:** L12.p1.loop.kappa.Q denotes visit 24 (see the indexing note at the top).
- **Scopes:**
  - @visit: one pass;
  - @layer: all passes of a shared-weight layer;
  - @pass: every layer in pass p.
- Interventions at @layer and @visit are different experiments. The manifest records which scope was used.

**Sites, by sub-module:**
- **attn_res:** src[j], rms[j], logit[q][j], alpha[q][j], x.
- **loop:** beta[s][j], m[s], n[s], h[s] (rank 64), Fh, Gh, kappa[s], gamma[s], xprime[s].
- **norm:** xi_q, xi_k, xi_v, u_hat.
- **attn:**
  - q, k_raw, v_raw, a_dyn, k_conv, v_conv, tau, q_hat, k_hat, v_hat, r_hat, sink_z, lse, gate, a, attn_pre_sconv, o_attn;
  - o_attn.taps[0..3] (the D8 split);
  - probs, available only as reducers (top-k, entropy, mass-on-set) or by recompute.
- **moe:** router_logits, sel, topk_ids, topk_w, margin, act[8×1152] (GF's neuron basis), expert_out[8], F_raw, o_moe, o_moe.taps.
- **block:** partial_after, blocks[i], rho[k] (rounding residuals, D2).
- **out:** alpha_out, y_pre_norm, logits_pre_cap, logits.
- **global:** weights.* (read-only dequant views), kv[visit][pos], conv_state[visit].

### 8.2 Intervention primitives

These are program transformations [S interp §3]:

```
tap s => sink | subst s <- e(s, earlier sites, consts, cache C) | reduce s => agg | fork (v,pos) => k
```

Derived operations:
- ablate_zero, ablate_mean(μ_s), steer(+a·d), patch(from=C, mask);
- force_route(ids, w);
- cut_loop (κ←1, γ←0); force_beta(onehot);
- msg_source(pass p′ | prompt r | zero) — time-shift patching;
- coord(s, 2026|2027, v);
- passes(T), ignoring is_varloop (research flag);
- kv_share(policy per pass);
- skip(layer | pass);
- sae_splice as the delta form (H3).

Python lambdas are traced into ITL expressions. An arbitrary callback forces a host round trip, and the manifest marks the run non-verifiable.

### 8.3 Overhead tiers
1. **Production plan.** No hooks exist. The PSO hash set is recorded, and CI asserts it does not change.
2. **Blit taps** on values already in memory: block partials, x′, A, F, logits. Compute PSOs stay byte-identical.
3. **Epilogue variants** via function constants, for values that fusion removes: α, r, β, h, κ, γ, per-write o_w, router logits, acts. They must keep the same rounding sequence, and L1 proves this bitwise. Their throughput is measured in P15; the estimate is 0.6–0.9× the fused plan.
4. **Recompute kernels** for O(T²) sites.
5. **Substitution plans** are separate cached plans.

The unfused **interp plan** (M3) materialises every site.
- Estimated at 0.3–0.5× fused prefill [E].
- It stays authoritative: fused plans must match it bitwise.

### 8.4 Determinism contract, including prefill = decode
- **Contract.** It is stated in §1 G2. Mechanisms are in §6.5. Sampling uses Philox(seed, seq, pos).
- **Prefill vs decode.** Prefill GEMMs use mma8x8, whose accumulation tree is undocumented. Probe P18 measures:
  - (a) mma row-independence and run-to-run determinism;
  - (b) whether some scalar fma ordering reproduces mma bits.
- **Decision ladder:**
  1. If (b) holds, decode GEMVs emulate the mma per-element tree, and the contract is full.
  2. Else, if (a) holds, decode runs mma-shaped tiles with M padded to 8. P6 measures the bandwidth cost of this against the tuned GEMV before it is adopted. If the cost is > 15%, use option 3.
  3. Else, a canonical scalar-tree GEMM is used in C-mode prefill for research runs (slower, P-measured), and the fast prefill is labelled "within tolerance".
- **Attention needs the same treatment.** Prefill and decode must share the QK dot tree over d = 128 and the 256-key online-softmax chunking, with prefill tiles aligned to 256-key chunks.
- This is an **M4 gate, not an M3 gate.** M3 only requires decode = decode and prefill = prefill under batch and plan changes.

### 8.5 Capture store, replay, time travel, jobs

**Store layout:**

```
run_<uuid>/manifest.json   model+tokenizer sha, HF commit shas, SGLang sha, pack sha, engine git sha, metallib+PSO hashes,
                           plan_id per step, mode C|S|FAST, T, term + hash, site schema, seed, machine.json, job shard map
tokens.u32  index.bin  sites/<site>.bin (4 KB header; token-major, fixed stride, 16 KB-aligned chunks; numpy.memmap-able)
sparse/<site>.{ids,vals}  stats/<site>.npz  kv/  snapshots/  shards/done.bitmap
```

**Writer.** Shared-storage rings feed a writer thread that does pwrite with F_NOCACHE. Backpressure blocks by default.

**Sizes [E]:**

| Capture | Size |
|---|---|
| Every o_w | 442 KB/token bf16 |
| Neuron activations | 885 KB/token |
| Shares only | ~60 KB/token |
| GF 13,233-token set, full capture | ~19 GB |

**Replay.** The log holds scheduler events, tokens, RNG counters, edits and per-step logit hashes. On divergence, debug replay hashes every visit and bisects to the offending kernel. MTLCaptureManager can capture any step t of a replay.

**Time travel:**
- global KV is append-only and is forked by CoW pages (F2);
- ring and conv evictions are logged at about 160 KB/token [E], with a checkpoint every 256 steps;
- acceptance test: restore(t) followed by replay matches bitwise.

**Jobs (ix-jobs).** Multi-hour capture and lens runs are split into idempotent shards (doc ranges).
- Each shard is fsynced when complete and recorded in the done bitmap.
- Resume skips completed shards.
- Thermal pause and sleep pause are recorded.
- Background-load detection marks timing data, not results.

### 8.6 Tracing
- os_signpost intervals, mirrored to Perfetto JSON with tracks for plan, step, visit and kernel, carrying bytes and FLOPs from .meta.json. This gives automatic per-visit rooflines.
- MTLCounterSampleBuffer at stage boundaries (Apple GPUs lack dispatch-boundary sampling [S slang-rhi #963]).
- ProcessInfo.thermalState and IOReport power. IOReport is a private API and is flagged as such. powermetrics needs the user to run sudo.

### 8.7 Gradients and lenses (fixes the missing fast differentiable path)

**Tier A, in-engine forward:**
- capture, patching, steering, routing forcing, κ/γ/β surgery, SAE splices, lenses, reducers.
- **Finite-difference JVP:** paired forward runs subst s ← s ± ε·d, batched as virtual sequences that share the prefix (fd_jvp_pair). This gives J-lens columns and directional attribution at Metal speed. It is fp32-limited; ε is chosen by sweep and reported.

**Tier B, true gradients.** Port golden/ to MLX (ref_mlx, autodiff on Metal) and feed it engine captures at chosen sites.
- If mlx-lm PR #2086 loads Base (checked in M0), it is used as the starting point.
- Attribution patching and AtP* run here.
- Speed is unknown but expected to be minutes per sweep, not hours [E].

**Tier C (M12).** ITL-derived JVP kernels, with derivative rules proved over ℝ.

**Tuned lens without a 170 GB dump:**
1. Stream the engine over 23,750 docs, accumulating per-site sufficient statistics XᵀX and XᵀY in fp64. That is 48 sites × 2 × 42 MB ≈ 4 GB.
2. Closed-form ridge initialisation per site.
3. A short KL fine-tune on a 2,000-doc subset, time-sliced with the engine on the same GPU.

This deviates from Belrose et al.'s pure-KL training, so both variants are reported.

**Coda lens.** Sub-graph execution: run L18–23 from a supplied (𝔅, P) over the full sequence with scratch KV for visits 42–47. Lens sites are batched as virtual sequences. Cost ≈ 6/48 of a forward per site per doc [E].

### 8.8 Goodfire reproduction (exit list for M2 on the reference, M4 on the engine)

GF's model is not stated; it is most likely instruct, but that is unknown [S GF]. Every item is therefore run on **Base and instruct** (the instruct weights are an extra ~20 GB download [E]).

| GF item | Mechanism | Cost [E] |
|---|---|---|
| Data | FineWeb sample-10BT, 1–2 pinned parquet shards with hashes; seeded doc sampler; 400 docs / 13,233 tokens. GF's truncation is unknown, so use "first 33 tokens after BOS" and document it, plus a full-doc variant. Lens sets: 23,750 train and 1,250 eval docs. | download a few GB (shard sizes unknown) |
| F4 information flow | decomp_share_reduce per reader stream (Q, K, V, MoE), including s_ρ; mean s_w per (reader, writer) | ≈ prefill speed; < 1 min on the engine, overnight on the reference |
| F5/F6 writer→reader cosines | weights.* dequant: 3,538,944 w2 columns × (56 + 48) queries; top 0.001%, \|cos\| ≥ 0.30. GF reports 3,490 pairs [S]. | one ~0.85 GFLOP GEMM plus a select |
| Outlier stats (+32.4, 46% of ‖·‖²) | stats_reduce on the RMS-normalised partial, the block and x (GF's choice of tensor is unknown, so all three); coordinates 2026 and 2027 | negligible |
| F7 d2027 writers | coordinate taps on o_attn and o_moe over 96 sublayer visits; expect spikes at L17 in p0–p1 and a negative spike in p2 | negligible |
| F8 cross-loop β | beta taps for p1 and p2, all 4 streams | negligible |
| Gap analysis u·δ | taps on v̂2 and v̂3 of the bank plus the u_s rows (queries scaled by H^-½) | small |
| F9 lenses | logit lens (lens_unembed_M48), tuned lens (§8.7), coda lens; metrics are top-50 inclusion and mass on the model's top-50 | hours [E] |

**Noise floor.** A Base-vs-instruct (or any A/B) difference counts as real only if it exceeds max(95% bootstrap CI over docs, 3× numeric drift). Numeric drift is defined as the same metric computed in C-mode vs X-mode on the reference.

The cheap first test is the cosine between Base and instruct for every query, controller and w2 column.

**Exit criterion.** A qualitative match on F4 (recency bias, β favouring block 3), F7 and F8. F9 numbers are reported without any asserted ordering. Absolute numbers are reported side by side; they are not expected to match.

### 8.9 Extension experiments
- **E1.** Pass-count sweep T ∈ {1..8} on non-varloop Base: NLL, KL to T=3, and the d2027 and β trajectories. Compare against TML-d24-varloop-research.
- **E2.** Loop-counter probe: time-shift the message (feed p2 the p0 message), check where clean-up happens at T=4, and linearly probe pass identity from x′. Settle A4 first.
- **E3.** Message ablation and patching: cut_loop, force β₂ or β₃, counterfactual m from another token or prompt, and coordinate-wise patching of v3 (d2027 alone vs the top-5 coordinates) → β → logits.
- **E4.** Steering d2027: clamp it to the p2 value at the end of p0 or p1; conversely, hold it high into the coda.
- **E5.** Controller geometry: SVD of P, F and G; κ/γ distributions; single-direction ablations.
- **E6.** Routing across passes: Jaccard of top-8 sets, entropy per pass, pass-specialised experts, forced-routing replay.
- **E7.** KV per pass: CKA and cosine across passes; attention-shift across passes; a share-cache quality/memory trade-off that cuts core KV 3×.
- **E8.** Exact DLA through depth (D7), and path patching on depth-wise vs cross-loop edges.
- **E9.** Short-conv token mixing (D8): how much cross-token information bypasses attention, including the dynamic k/v taps on L5, L11, L17 and L23.
- **E10.** Writer/reader analysis extended to wo columns, sconv taps and controller rows; activation-weighted writers; Base vs instruct.
- **E11.** Adaptive early exit: gate p2 on coda-lens agreement after p0 or p1, and measure KL vs speedup.
- **E12.** Long-context loop dynamics up to 512K: β, κ, γ and d2027 vs L (τ goes live above 8192), sink mass and gate_attn per pass.
- **E13.** Fixed-point behaviour: ‖v3^[p] − v3^[p−1]‖ and the contraction ratio as T grows.
- **E14.** Quantisation vs mechanism: C vs S vs X modes; flips in d2027, β, routing and the lens metrics.
- **E15.** NDIF Looped Lens Challenge parity: per-pass tuned lenses, FD-JVP J-lens, coda-lens substitution sites. Follow the NDIF readout rules.
- **E16.** Base↔instruct drift via DSpark acceptance at visits [5, 23, 41, 48].

---

## 9. Hardware probes, cost model, autotune

### 9.1 Already measured on this machine [M]
- hw.perflevel0.physicalcpu = 12; perflevel1 = 4.
- P-cluster L2 16 MiB; E-cluster L2 4 MiB; P L1d 128 KiB.
- hw.pagesize = 16384; hw.cachelinesize = 128; hw.memsize = 68719476736.
- iogpu.wired_limit_mb = 0.
- Toolchain: cargo/rustc 1.97.0, zig 0.15.2, uv 0.12.5, Apple metal 32023.883.
- Not installed: elan, lean, lake, nix.

### 9.2 Probes

**Rules for every probe:**
- writes machine.json (sysctl, MTLDevice limits, pmset, thermalState, OS build);
- 5 warm-up runs + 30 timed runs; reports p10/p50/p90;
- rejects a run if CV > 5%, if thermalState changes, or if background load is detected (other agents share this machine [S AGENTS.md]);
- checks correctness against fp64 before timing;
- interleaves A/B comparisons.

| ID | Measures | Decides |
|---|---|---|
| P1 | DRAM read/write/copy/triad, 1 MB–32 GB, vector widths, shared vs private | BW_eff(ws), the SLC knee |
| P2 | 8-of-128 expert-slab gather in NVFP4 layout | scale interleaving in the pack |
| P3 | SLC reuse window | redundant-prologue fusion; pass-major reuse (expected no) |
| P4 | mma8x8 peak for half/bfloat/float; tiled GEMM | F_eff; whether bf16 MMA is native or emulated (D3) |
| P5 | NVFP4/MXFP8 decode ALU cost | decode variant set |
| P6 | Expert GEMV M = 1..16; grouped GEMM with real routing histograms; **mma-padded decode vs GEMV bandwidth** | T_moe; §8.4 ladder option 2 |
| P7 | Per-dispatch/barrier/command-buffer cost; ICB vs argument tables; concurrent dispatch + memoryBarrier | t_barrier; ≤ 250-group feasibility; replay method |
| P8 | GPU→CPU flag latency | stop-check lag |
| P9 | P vs E host tasks; tokenizer on 1M tokens | thread placement |
| P10 | recommendedMaxWorkingSetSize; residency eviction | memory budget |
| P11 | SSD sequential/random read; capture write bandwidth; mmap faults (fresh file + F_NOCACHE, no purge) | load time, snapshot restore, capture cap |
| P12 | 15-minute thermal soak (bandwidth, GEMM, decode), AC and High Power | η_th(t), chunk pacing |
| P13 | Power: IOReport, or powermetrics run by the user | J/token |
| P14 | U_emp(n) within and across sequences; cross-pass expert overlap | spec/batch gates |
| P15 | Capture overhead per tier | debug-plan cost |
| P16 | Fixed vs free split cost | determinism tax (FAST may relax it if > 3%; C never does) |
| P17 | Cost of fast math off; (c) implicit contraction check; cost of ITL polynomial transcendentals | A-CONTRACT; D1 |
| P18 | mma8x8 (a) row independence and determinism, (b) scalar-tree emulability | §8.4 |
| NP1 | FTZ for fp32 and fp16 in add, mul, fma, convert | A-FTZ; semantics flag |
| NP2 | simd_sum determinism, 1000 reruns with SHA | A-SIMD |
| NP3 | precise:: ULP vs FloatLib | A-ULP |
| NP4 | bf16 conversion RNE | A-RNE |

### 9.3 Cost model

```
T_tok(B,{L}) = Σ_v [ max(Bytes_v/BW_eff, Flops_v/F_eff) ] + G·t_barrier + T_head(B) + T_sample + t_sync
Bytes_v      = W_dense_v(fmt, p>=1 adds 4.7 MB controllers) + U_v(B)·w_exp_v + Σ_i KV_v(L_i) + ring 4 KB·min(L,1024)
T_pre(C,L0)  = Σ_v max( (W_dense_v + U_v(C)·w_exp_v + KV_read)/BW , (2C·P_v + A_v(C,L0))/F ) + G·t_barrier
A_v          = 4·C·(L0 + C/2)·24·128 (global) ; 4·C·1024·24·128 (local)     BW, F each × η_th(t)
U(n)         = 128·(1-(120/128)^n) until P14 replaces it with U_emp
```

Inputs:
- per-dispatch bytes and FLOPs come from .meta.json;
- BW_eff and F_eff come from P1/P4/P6;
- t_barrier comes from P7.

**Exit criterion (M8):** the model predicts within ±10% of measured times across the grid.

### 9.4 Autotune
- **Search space.** Only the parameters of proven templates. In C-mode that means only parallelism and tiling that leave the per-element tree unchanged, so by R2 tuning cannot change bits. In FAST everything may vary, subject to the KL gate.
- **Search.** Prune configs whose roofline prediction is > 1.5× worse, then successive halving (3 → 10 → 30 runs). Each candidate must pass K1 and an L2 bitwise check first.
- **Cache.** ~/.cache/inkling-engine/tune.db (SQLite), keyed by (IR hash, RTree hash, shape bucket, dtypes, registryID, OS build, metal version, power mode).
  - Hard invalidation on any OS or compiler change.
  - Soft invalidation from a sentinel: if a kernel runs > 1.2× its cached p50 for 50 samples while thermal state is nominal, re-tune it when idle.
  - tuned.lock pins the configuration for reproducible research runs.

---

## 10. Repository layout

```
inkling-engine/
  TRUST.md  ASSUMPTIONS.md  PLAN.md
  lean/spec/        lean-toolchain(v4.37.x) lakefile.toml  (Mathlib v4.37.1, FloatLib pinned commit)
    Spec/{Model,AttnRes,Loop,Moe,Attn,Conv,Quant,Decomp,Facts,Cache,Hooks,Routing,SpecDecode}.lean
    Tile/{Syntax,Scalar,Sem,SemR,SemBits,RTree,Schedule,VC,EmitMSL,ParseMSL,Roundtrip}.lean
    Tile/Rewrite/{Fuse,SplitK,OnlineSoftmax,DequantFold,TauElide,Layout}.lean
    Tile/Kernels/{DenseGemv,ExpertGemv,ExpertGemm,AttnSplitKV,AttnPrefill,AttnRes,Ctrl,Rms}.lean
    Host/{KvSlot,Ring,Alloc,Planner,Capture}.lean
    Exe/{EmitPlan,EmitKernels,InklingRefToy}.lean   ffi/st_reader.c
  lean/anneal/      lean-toolchain(v4.35.0), no Mathlib; IxCore/{Model,Spec,Proof}.lean
  rust/crates/  ix-core(no_std; receipts/) ix-weights ix-metal ix-kernels ix-model ix-plan ix-trace ix-jobs
                ix-spec ix-py ix-cli ix-probe
  kernels/          handwritten MSL (authoritative until replaced bit-equal)
  generated/        ITL output *.metal *.vc.lean *.meta.json (checked in)
  golden/           uv project: ref/{inkling2_ref,dequant,rounding_c,tokenize}.py  ref_mlx/  certs/  dumps/
                    tolerances.toml  cuda_day/ (SGLang dump scripts + manifest)
  interp/           gf_repro/{fig4_flow,fig5_6_weights,fig7_d2027,fig8_beta,gap,fig9_lens}.py
                    ext/{E1..E16}.py  noise_floor.py
  data/             fineweb shard list + hashes, doc samplers, pinned doc-id lists
  bench/  probe/    grid.toml results.jsonl machine/ thermals/ protocol.md
  vm/anneal-x86/    Nix/Lima/UTM recipe
  justfile          gold | test | e2e | lean | vc | emit | self-bitwise | anneal | probe | tune | bench | soak | repro
```

**Gates:**
- **just lean** builds both projects and runs rg -n 'sorry|admit|axiom|native_decide' against an allowlist.
- **just emit** fails on any uncommitted diff in generated output.
- **Pre-commit:** test and lean.
- **Nightly:** e2e, self-bitwise, bench, anneal.

---

## 11. Milestones (one engineer at ~40 h/week plus agents; serialized calendar)

**How agents are used:**
- Agent lane: Lean boilerplate, tests, port transcription, probe harnesses. These overlap with the human lane but never on the critical path.
- Human lane: judgment on kernels, numerics and proofs.

All efforts are [E].

| # | Weeks | Milestone | Exit criteria |
|---|---|---|---|
| M0 | 1–2 | Bring-up | See below |
| M1 | 3–7 | Golden oracle + anchor (critical path) | See below |
| M2 | 8–9 | Early science on the reference + Lean spec v0 | See below |
| M3 | 10–20 | Interp-plan Metal engine (handwritten MSL, C-mode) | See below |
| M4 | 21–23 | Goodfire on the engine + full determinism contract | See below |
| M5 | 24–28 | Fast decode v1 + FAST mode | See below |
| M6 | 29–32 | Extensions wave 1 | See below |
| M7 | 33–36 | Fast prefill + patching + long context | See below |
| M8 | 37–39 | Planner + autotune | See below |
| M9 | 40–46 | ITL S0 → S1 | See below |
| M10 | 47–50 | Host proofs + Anneal | See below |
| M11 | 51–53, optional | Spec decode | See below |
| M12 | open | Extensions wave 2 | See below |

**M0, weeks 1–2: bring-up**
- Weights: download Base and pin its HF commit SHA. Download instruct (decision D5). Hash everything and check the inventory of 1244 tensors against the index.
- Tokenizer: Rust parity on 10K docs; record BOS behaviour.
- Probes: P1, P4, P7, P10, P11, P17, P18, NP1–NP4.
- Toolchain: install elan, build both lake projects, check FloatLib/Mathlib compatibility. Budget 1 week of Lean ramp-up; it overlaps with M1.
- Check whether objc2-metal exposes MTL4CommandQueue and argument tables. If not, record the Metal 3 fallback.
- Check whether mlx-lm PR #2086 and llama.cpp load **Base** with 3 passes and no MTP; record their tok/s and logits.
- Book the CUDA rental (decision D4).
- Fetch the full inkling2_attn.py, sconv.py, inkling2_sconv.py and DSpark rnn_hidden source into refsrc/.

**M1, weeks 3–7: golden oracle and anchor (critical path)**
- golden/ref, layer-streamed, with profiles X and C.
- CUDA day: SGLang ffc106df on Base, per-site dumps for 16 prompts × {17, 1025, 8193, 9000}.
- Settle nibble order, MXFP8 scale layout and conv dtype.
- Prove Q1 and Q2, and produce the Q2 scan certificate.
- **Exit:**
  - reference vs dumps: top-1 ≥ 99%, mean KL < 1e-2 over 4K tokens;
  - plausible FineWeb PPL;
  - T = 1..5 runs whose NLL is reported, not just "runs without errors".

**M2, weeks 8–9: early science on the reference, and Lean spec v0**
- On the CPU reference, overnight jobs on Base and instruct: F4 (with s_ρ), F5/F6, F7, F8, logit lens.
- Lean (agent lane): D1–D6, S1–S3, H1–H3, no sorry; the toy (d=8, 2 experts) #eval agrees with golden/ to 1e-6.
- **Exit:** first research report with the noise floor applied.

**M3, weeks 10–20: interp-plan Metal engine (handwritten MSL, C-mode)**
- All sites materialised; prefill and decode; T configurable; capture store; replay log; per-op diffs; GPU-side sampling in its unfused form.
- **Exit:**
  - L2 per-kernel bitwise for every non-mma kernel; mma kernels within envelope;
  - end-to-end KL < 1e-3 and top-1 ≥ 99.5% against X at {17, 1025, 8193, 9000};
  - L1 self-bitwise passes across batch, plan and hooks;
  - prefill throughput ≥ 0.3k tok/s.

**M4, weeks 21–23: Goodfire on the engine, plus the full determinism contract**
- Decomposition reducer, lenses (logit, tuned via ridge + KL, coda), H4/H5 cone patching, P18 ladder applied.
- **Exit:**
  - §8.8 table reproduced on Base and instruct;
  - Base-vs-instruct weight-cosine report;
  - prefill-captured equals decode-captured (bitwise, or with the documented ladder outcome).

**M5, weeks 24–28: fast decode v1 and FAST mode**
- G1–G7 chain, ≤ 390 groups; batch twins up to M=8; precoded graphs; binary archives; FAST repack with KL gate.
- **Exit:**
  - C-mode ≥ 60 tok/s at 2K, bitwise equal to the interp plan;
  - FAST ≥ 95 tok/s at 2K, gate passes;
  - production PSO hash gate in CI;
  - cold start ≤ 30 s.

**M6, weeks 29–32: extensions wave 1**
- E1–E7 on Base, with instruct contrasts where relevant.
- **Exit:** written report with a causal test for each GF correlational claim.

**M7, weeks 33–36: fast prefill, patching, long context**
- Grouped MoE GEMM, prefill attention, clean/corrupt CoW batching, prefix snapshots, resumable jobs.
- **Exit:**
  - prefill ≥ 0.8k tok/s at 4K in C-mode, bit-equal to the interp plan (or labelled per the P18 ladder);
  - a 48-visit × 33-position patch sweep over 100 docs in < 10 min;
  - one 128K run and one 512K run complete and resume after an interruption.

**M8, weeks 37–39: planner and autotune**
- PL1 proved; replanning; tune.db; cost model.
- **Exit:**
  - cost model within ±10%;
  - chosen plan within 10% of the grid-best;
  - plan switches bit-neutral at 128K.

**M9, weeks 40–46: ITL S0 then S1**
- K1 VCs for every kernel (S0), then S1 families with K2, K3, A1, R1–R3.
- **Exit:** ≥ 3 families within 10% of handwritten and bit-equal; otherwise apply the kill rule.

**M10, weeks 47–50: host proofs and Anneal**
- VM recipe; ix-core receipts for S1, S2, unpack and validate; F3 via Anneal v2 or Verus; aarch64 exhaustive cross-check; Tier-2 host theorems.
- **Exit:** receipts committed, or the Verus/Kani switch documented.

**M11, weeks 51–53, optional: spec decode**
- P14-gated suffix decoding; DSpark α on Base; Gumbel repro mode; CI checks spec-on equals spec-off.
- **Exit:** ≥ 1.15× where it is enabled, otherwise off.

**M12, open: extensions wave 2**
- E8–E16; Tier-B MLX gradients; Tier-2/3 theorems; megakernel; 4-bit FAST.

**Totals [E]:**

| Point | When |
|---|---|
| First research results (reference) | ~week 9 |
| Engine-based Goodfire reproduction | ~week 23 |
| Fast decode | ~week 28 |
| Through host proofs (M10) | ~50 weeks |

These are honest single-engineer figures. The judges found every proposal's parallel-lane timelines optimistic.

---

## 12. Risks and kill criteria

| # | Risk | Kill / pivot |
|---|---|---|
| R1 | Wrong oracle (dequant, sconv indexing, τ, sinks, ClipS double rounding) | The CUDA day is budgeted in M1. If the reference misses the dump targets 2 weeks after the dumps arrive, stop all kernel work. If the CUDA rental is impossible, anchor to mlx-lm (only if it loads Base) and label every claim "anchored to mlx". |
| R2 | Prefill = decode bitwise is infeasible (P18) | Follow the §8.4 ladder. If scalar-tree prefill drops below 0.3k tok/s, relax to "decode replays prefill within a measured tolerance" and state it in every manifest. |
| R3 | ITL scope creep | §4.1 kill rule: freeze at S0. |
| R4 | C-mode cost (fast math off, polynomial transcendentals, fixed trees) | If C-mode falls below 0.75× FAST-without-requant, keep C-mode for research and use FAST for generation. D1 switches to precise:: intrinsics only if polynomials cost > 5% end to end. |
| R5 | Anneal immaturity (Stage 0; issues #27 and #33 open) | If the 200-LOC ix-core slot map is not receipted within 2 weeks of a working VM, switch to Verus/Kani. Anneal never gates M0–M9. |
| R6 | Barrier cost on M4 is higher than M3's 5.6 µs | If P7 shows > 8 µs, push the redundant-prologue fusion and ICB replay earlier, and move the megakernel into M8. |
| R7 | FAST fails the KL gate | Use the partial-int8 ladder (§7.5). If all of it fails, ship C-mode at ~70 tok/s and rely on spec decode beyond L*. |
| R8 | Base ≠ GF's model | Not a kill. Run both, apply the noise floor, report Base as new results. |
| R9 | Capture/SSD bandwidth | Streaming reducers are the default. Below 2 GB/s sustained (P11), lens training runs online only. |
| R10 | Thermals and other agents | Paired, interleaved benches with n ≥ 5 and ≥ 3 SE. Refuse to commit tuning results under load. Battery and Low Power runs are tagged. Tuning never changes bits (R2), so a bad tune is a speed bug only. |
| R11 | Memory pressure | Golden and engine are co-resident only for short contexts. Never raise the wired limit without approval. Capture rings are sized by the planner (PL1). |
| R12 | Lean toolchain skew (4.35 / 4.37 / 4.38-rc) | Keep two projects; duplicate the shared integer definitions and cross-check them by #eval. If FloatLib breaks on an upgrade, stop upgrading. |
| R13 | Proof backlog | Apply the §5.2 tier ladder: drop Tier 3, then Tier 2. Tier 0 is never dropped. |
| R14 | No speed edge over mlx-lm or Strata | Acceptable if within 2× of the best port. The interpretability goal stands. |

---

## 13. Open decisions for the user

| # | Decision | Default |
|---|---|---|
| D1 | C-mode transcendentals: ITL polynomials, bit-reproducible on the CPU | Polynomials. Alternative: precise:: intrinsics with an envelope, which loses CPU bit-exactness for exp/tanh/sigmoid kernels. |
| D2 | Strictness of prefill = decode if P18 fails | Ladder in §8.4 |
| D3 | bf16 vs half inputs for prefill MMA, if bf16 MMA is emulated (P4) | Stay bf16 unless P4 shows ≥ 1.5× for half; a half path needs its own canonical definition |
| D4 | Rent one CUDA GPU (B200/H100-class) for about a day for SGLang dumps | Yes. Needs the user's account and budget. No personal data goes into job metadata. |
| D5 | Download the instruct checkpoint (~20 GB [E]; 325 GB free [M]) for the A/B | Yes |
| D6 | Order: extensions wave 1 (M6) before fast prefill (M7) | Yes. Swap if speed matters more to you. |
| D7 | Anneal VM: local x86_64 emulation (speed unknown) vs a small cloud VM | Local first |
| D8 | sudo for powermetrics; raising iogpu.wired_limit_mb | No by default |
| D9 | GF data truncation rule (method unknown) | First 33 tokens, plus a full-doc variant |
| D10 | Lean pin v4.37.x for the spec | Yes; revisit if FloatLib/Mathlib don't align |
| D11 | License review: FloatLib MIT, VeriTile MIT, AIRLean Apache-2.0, Anneal Apache-2.0 [S leangpu]; TileCert and LePallas unknown | Use only MIT/Apache sources |
| D12 | Contribute an M4 Max / macOS 26.5.2 hardware profile to AIRLean, so it can run in CI | Yes, in M9 |

---

## 14. Sources

**Checkpoint and reference implementation:**
- **HF-B:** huggingface.co/thinkingmachines/Inkling-2-Mini-Base, config.json, safetensors index and header. Local copies:
  - /private/tmp/claude-501/s/418748911588/scratchpad/hfcfg/
  - /private/tmp/claude-501/s/418748911588/scratchpad/specdecode/hdr.json
- **HF-I:** huggingface.co/thinkingmachines/Inkling-2-Mini, config.json with mtp_config.
- **SGLang PR sgl-project/sglang#51926, head ffc106df9d1c59cc5e950f26fb728d363344e635.** Local copies at /private/tmp/claude-501/s/418748911588/scratchpad/refsrc/ and /private/tmp/claude-501/s/418748911588/scratchpad/goodfire/sglk/. Short names:

| Short | File |
|---|---|
| M | srt/models/inkling2.py |
| CFG | srt/configs/inkling2.py |
| AR | inkling_common/inkling2_attn_res.py |
| ARK | kernels/ops/attention/inkling2_attn_res.py |
| LP | inkling_common/inkling2_loop.py |
| LK | kernels/ops/elementwise/inkling2_loop.py |
| ATT | inkling_common/inkling2_attn.py |
| MOE | inkling_common/inkling2_moe.py |
| RQ | jit/csrc/inkling2/routed_quant.cuh |

- **refmath:** /private/tmp/claude-501/s/418748911588/scratchpad/plan/refmath.md.

**Interpretability:**
- **GF:** https://www.goodfire.com/research/interpreting-inkling-2-mini (Nov 20, 2026). Text at /private/tmp/claude-501/s/418748911588/scratchpad/goodfire/page.txt.
- **NDIF:** http://ndif.us/looped-lens-challenge
- Tuned lens: arXiv 2303.08112. nnsight: arXiv 2407.14561. pyvene: arXiv 2403.07809. AtP*: arXiv 2403.00745.
- Thinking Machines, "Defeating Nondeterminism in LLM Inference", thinkingmachines.ai blog.

**Verification tools:**
- **Anneal:** https://github.com/google/anneal at 694bbfac. Local clone at /private/tmp/claude-501/s/418748911588/scratchpad/anneal-src/anneal/. Files cited: docs/alpha.md, docs/semantics/PROFILE_CARD.md, trusted/rustc-capture/src/lib.rs:723-725, trusted/lean/lean-toolchain, theory/Anneal/Float/MlFormats.lean, docs/extending/aeneas-interop-bridge.md.
- **Lean and GPU verification** (READMEs at /private/tmp/claude-501/s/418748911588/scratchpad/leangpu/):
  - FloatLib: github.com/lean-dojo/FloatLib, arXiv 2609.19352
  - TorchLean: arXiv 2602.22631
  - VeriTile: github.com/VeriInfra-Lab/VeriTile, arXiv 2612.23724
  - TensorLean: arXiv 2612.05654
  - LePallas: arXiv 2612.14168
  - cuda-oxide: github.com/NVIDIA/cuda-rust
  - VerifiedGPU: bkase/verified-gpu
  - TileCert
  - AIRLean: github.com/qwopqwop200/AIRLean
  - Hesper
  - Flean
  - lean-hardware-float
  - LeanCert
- Verus, Kani and Aeneas are cited from prior knowledge and have not been re-fetched.

**Metal and prior ports** (local copies at /private/tmp/claude-501/s/418748911588/scratchpad/metal/):
- mlx-lm PRs #2061 and #2086 (M4 Max 39.3 tok/s, 933 tok/s prefill [SR]);
- mlx device.cpp:1153-1170, fp_quantized.h:338-343, allocator.cpp;
- llama.cpp PRs #32777, #32808, #32947, #33773, #32695, #34150, and ggml-metal-device.m;
- Strata / chrispatil tuning: tune_readme.md (M3 Max profile, 651 groups × 5.6 µs [SR]);
- MSL spec: developer.apple.com/metal/Metal-Shading-Language-Specification.pdf. The math-mode and contraction pragma names have not been re-verified.
- slang-rhi PR #963 (counter sampling).

**Speculative decoding:**
- Leviathan et al., arXiv 2211.17192; Chen et al., arXiv 2302.01318
- SuffixDecoding: arXiv 2411.04975
- vLLM study: arXiv 2601.11580
- MoE spec-decode cost: arXiv 2610.34440, 2610.38981
- DFlash: arXiv 2602.06036
- "Lossless Illusion": alphaxiv 2610
- Apple-silicon spec study: arXiv 2607.17283

**Other systems lessons:** CompCert/Csmith (PLDI 2011), seL4 (SOSP 2009), Fiat-Crypto (S&P 2019), HACL* (CCS 2017).

**This machine:** sysctl, toolchain versions, AGENTS.md (multiple agents share the machine).

## 15. Judge-issue coverage map

**Flaws fixed:**

| Flaw | Where fixed |
|---|---|
| T21 false | Q1/Q2 scoped to code × scale |
| Decomposition rounding | D2/D4 with ρ pseudo-writers; B4 |
| Boundary MoE read | D3 |
| Alias bug | Indexing note at the top, §8.1 |
| 7,216 vs 8,600 | §6.2 |
| Three-stream fan-out | §6.2 |
| Impossible 4 groups per visit | §6.3 |
| Short-prompt TTFT | §7.3 |
| Prefill vs decode | §8.4, P18 |
| Two C-mode builds | D1: one canonical |
| τ-elide in F semantics | R3, Bits semantics |
| Bitwise vs precise:: | D1 polynomials |
| mma padding unanalysed | P6 + ladder |
| Unfused plan overhead | §8.3, M3 exit |
| Weak decode target | M5 at 60/95 tok/s |
| FAST at low priority | M5 |
| Unsourced F9 ordering | Removed |
| "T runs without errors" exit | NLL reported |
| CUDA anchor as last resort | Budgeted in M1 |
| Too many parallel lanes | Serialized calendar, §11 |
| Spec decode built before evidence | P14-gated, M11 |

**Gaps covered:**

| Gap | Where covered |
|---|---|
| Early value | M2 runs GF on the reference; mlx-lm checked in M0 |
| PSO explosion | §6.7 |
| MTL4 bindings | M0 |
| Lean ramp-up | M0 |
| Tokenizer | §5.4, M0 |
| FineWeb plan | §8.8 |
| Golden memory | §7.1 |
| Theorem cut ladder | §5.2, R13 |
| Indexing / ATT read | M0, A4 |
| fp contraction | P17c |
| FTZ-aware model | §4.4 |
| Spec↔checkpoint validation | CUDA day |
| Revision pins | §7.1 manifest |
| Ports loading Base | M0 |
| Debug throughput | §8.3 |
| Gradients | §8.7 |
| Long-context prefill | §7.4 |
| sconv token taps | D8, E9 |
| Pass-major batching | §7.2 |
| Checkpoint/resume | §8.5 |
| Noise floor | §8.8 |
