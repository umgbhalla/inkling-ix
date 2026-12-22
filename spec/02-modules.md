# 02. Modules

Bottom-up. A crate may depend only on crates in rows above it. Each crate has: purpose, public surface, invariants, Lean counterpart, tests.
Crate prefix `ix-`. Workspace built with Cargo + [mbx](https://github.com/jdx/mr-boxington) (shared compile cache across agent worktrees).

~~~text
layer 0  ix-spec  ix-numerics
layer 1  ix-tensor  ix-weights  ix-tokenizer
layer 2  ix-ref (CPU: fp64 + C-mode)        ix-metal (device, buffers, pipelines)
layer 3  ix-kernels (Metal ops, each with ix-ref twin)
layer 4  ix-model (visit graph executor)    ix-kv
layer 5  ix-runtime (sequences, scheduler, sampler, spec decode)
layer 6  ix-hwmodel  ix-plan  ix-search
layer 7  ix-interp  ix-trace  ix-monitor
layer 8  ix-bench  ix-cli  ix-py
side     ix-apple-private (quarantined, feature "private-apple")
lean/    Spec  Numerics  Proofs  Emit (emits model structure as data)
~~~

---

## ix-spec
**Purpose.** The model as data: config, 48-visit graph, (layer, pass) → visit → KV slot / conv slot maps, site table, tensor inventory.
**Surface.** `Config`, `Visit { layer, pass, kind: Local|Global, block }`, `visits() -> &[Visit; 48]`, `cache_slot(visit)`, `conv_slot(visit)`, `sites()`.
**Invariants.** Visit and slot maps are bijections; 1244 tensors present with expected dtype/shape.
**Lean.** `Spec.Model` defines the same structure; `lake exe emit-plan` emits JSON that ix-spec embeds at build time and diffs against its own constants.
**Tests.** Diff against SGLang `cache_layer_id/conv_layer_id` (refsrc/sglang/inkling2.py:194-209); tensor inventory against the checkpoint index.

## ix-numerics
**Purpose.** Every scalar rule: bf16/fp16 round-to-nearest-even, E2M1 (FP4) and E4M3/E8M0 (FP8) decode, NVFP4 block scales + per-tensor amax/outer scale, softcap, tanh/exp/rsqrt polynomials, fixed reduction trees. This is **cspec**.
**Surface.** Pure functions on bits, generated from `cspec/ops.toml` into Rust and an MSL header (`cspec.h`).
**Invariants.** Rust and MSL implementations are generated from the same table; no hand-written duplicate.
**Lean.** `Numerics.*`: decode tables exhaustive (`decide`), blockprod exactness (FP4 × FP8 scale exact in fp16/bf16).
**Tests.** Exhaustive over all codes; MSL vs Rust bitwise on GPU.

## ix-tensor
**Purpose.** Minimal strided views over mmap'd or device memory. No autograd, no broadcasting magic.
**Surface.** `View<T> { ptr, shape, strides }`, slicing, row access.
**Invariants.** Bounds checked in debug; alignment 16 KB for weights.

## ix-weights
**Purpose.** Load the single 19.5 GB safetensors by mmap; validate header; repack once into the layout kernels read (16 KB aligned, expert-major); hash every tensor.
**Surface.** `Checkpoint::open(path)`, `Packed::build/open`, typed accessors per tensor name.
**Invariants.** Packed bytes decode to exactly the original values (proved for the decode, tested for the repack by full hash compare).
**Anneal target.** Integer offset/bounds arithmetic on already-parsed header numbers (no overflow, in-bounds). JSON header parsing itself is not an Anneal target: capture refuses str iterators, external crates and floats [S https://github.com/google/anneal/issues/1023 ; https://github.com/google/anneal/blob/main/docs/alpha.md L212 ; https://github.com/google/anneal/issues/969].

## ix-tokenizer
**Purpose.** tiktoken-compatible BPE from tokenizer.json / tiktoken model.
**Tests.** Parity with the HF tokenizer on 10K documents; special token ids.

## ix-ref
**Purpose.** The readable CPU reference. Two numeric profiles over the same code:
- **X64**: fp64 everywhere (closest to exact ℝ; the accuracy yardstick).
- **C**: C-mode, every rounding point per cspec (the bit-exact target for kernels).
One file per refmath equation group: `embed.rs, attnres.rs, controllers.rs, sconv.rs, clip.rs, relbias.rs, attention.rs, gate_sink.rs, router.rs, experts.rs, softcap.rs, unembed.rs`.
**Surface.** `forward_token(state, token, profile, hooks)`, layer-streamed so it fits in RAM.
**Lean.** Each file names the Lean definition it mirrors.
**Tests.** X64 vs SGLang dumps (if rented) and vs llama.cpp/MLX ports; C vs X64 band.

## ix-metal
**Purpose.** Thin, safe wrapper over Metal (objc2-metal): device, residency set, zero-copy buffers from mmap (`newBufferWithBytesNoCopy`), pipelines, binary archives, command buffers, GPU timestamps. On M4 Max public counter sampling is stage-boundary only (atDispatchBoundary=false, timestamp counter set only) [M /private/tmp/claude-501/s/418748911588/scratchpad/prv/probe_out.txt]; per-kernel timestamps need one encoder per kernel, which changes the schedule, so ix-trace must label such timings as profiling-schedule timings.
**Invariants.** Typestate buffer lifetimes; every command buffer under the measured watchdog limit.

## ix-kernels
**Purpose.** Metal kernels, one op per `.metal` file, each including `cspec.h`, each with an ix-ref twin of the same name.
Kernel list: rmsnorm, attnres_mix, controller_keep_gain, qkvr_proj (bf16 GEMV, three input streams), sconv, l2clip, relbias, attention_local (SWA ring), attention_global (paged), gate_sink_combine, router_topk, experts_nvfp4, experts_mxfp8, softcap_unembed, sampler.
Variants per token count: decode (M=1), verify/batch (M=2..8), prefill (chunked GEMM).
**Invariants.** C-mode variants are bit-identical to ix-ref C; schedule variants share the same reduction tree (theorem R2). Preconditions: the spec lets Apple9 flush fp32 denormals (Feature Set Tables list fp32 denormals only for Apple11; sign of a flushed zero undefined), MSL permits RTZ or RTE, and Metal defaults to fast math. Our clean probe shows fp32 denormals flushed to zero in every math mode, and spec/05 records mul+add contracted to FMA even under safe mathMode [M, probes/results/CLEAN.md, spec/05], so the denormal behaviour must be pinned per pipeline by test, not assumed; ix-ref C-mode makes FTZ a switch and every pipeline is built with `-fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -ffp-contract=off` [S https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf p5; MSL v4.1 §1.6.3, §8.1, §8.2, §8.5]. RNE on this GPU is still to be measured.

## ix-kv
**Purpose.** KV and conv state: 40 local rings (1024 + chunk + spec depth), 8 global paged caches, conv states, prefix snapshots; tiers RAM → SSD.
**Invariants.** Ring sizing theorem S2; no page aliasing; rollback for rejected speculative tokens.
**Anneal target.** Page allocator, block tables, ring index arithmetic.

## ix-model
**Purpose.** Executes the visit graph: for each of 48 visits, run the op chain with the right weights, KV slot, conv slot, message bank. No model knowledge beyond what ix-spec provides.
**Surface.** `Model::step(plan, batch) -> logits | sites`.

## ix-runtime
**Purpose.** Sequences, continuous batching (B ≤ 8), chunked prefill, GPU sampler (temperature, top-k, top-p, min-p, seeded), stop rules, speculative decoding loop (drafters: n-gram/suffix, optional draft head), grammar masks.
**Invariants.** Spec-decode output distribution equals plain sampling (theorem L2); seeded runs replay bitwise.

## ix-hwmodel
**Purpose.** Machine description and probes: bandwidth curve (exposes SLC), matmul peaks, barrier / launch / commit latency, SSD sequential and random, thermal curve, watchdog limit. Produces `machine.json` keyed to (Mac model, macOS build, Metal compiler).
**Surface.** `probe all`, `Machine::load`, `cost(op, shape) -> seconds`.

## ix-plan
**Purpose.** Turns (mode, intervention term, L_in, L_out estimate, batch, context, capture budget) into a `Plan`: kernel variants, chunk sizes, KV dtype, spec depth, prefetch, re-plan points.
**Invariants.** Exact-mode plans are bit-neutral to each other (R2); lossy knobs only in FAST plans.

## ix-search
**Purpose.** Joint search over engine knobs × lossy model knobs, scored by ix-hwmodel cost then real runs; outputs plan tables per length region and the speed/accuracy Pareto front for FAST.

## ix-interp
**Purpose.** Sites, intervention terms (HookIR: capture, set, add, scale, ablate, patch-from-run, SAE splice), lenses (logit, tuned, coda), Goodfire decomposition reducer, cone patching.
**Lean.** HookIR denotation; H1 tap transparency, H2 erase, H3 identity substitution, H4 dependency cone.

## ix-trace
**Purpose.** Capture store (mmap + pwrite to SSD, F_NOCACHE), run manifests, replay log, Perfetto traces.

## ix-monitor
**Purpose.** Cheap always-on statistics plan: per-visit norms, routing histograms, keep/gain stats, rounding-residual share, attention entropy; streamed, bounded memory.

## ix-bench
**Purpose.** Accuracy grid and speed grid against baselines (spec/07-bench.md), paired interleaved runs, reports.

## ix-cli / ix-py
**Purpose.** `ix run | probe | bench | capture | patch | search | verify`; PyO3 bindings for notebooks.

## ix-apple-private (quarantined)
**Purpose.** Research-only access to undocumented Apple interfaces (spec/08-apple-private.md). Behind feature `private-apple`; never linked into exact mode unless a path is proven bit-identical.

## lean/
- `Spec`: model structure, visit/slot maps, refmath as definitions over a scalar typeclass.
- `Numerics`: FP4/FP8/bf16 definitions, exhaustive lemmas.
- `Proofs`: theorems in spec/04-verification.md.
- `Emit`: executable that writes model structure JSON for ix-spec.
- `anneal/`: Anneal specs for ix-kv / ix-weights scalar functions, on Anneal's own toolchain.
