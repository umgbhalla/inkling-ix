# Prior art: proving and modelling inference systems

READMEs read (by a forked agent, 2026-12-21); papers not fully read unless stated.

| Project | What it is | Lesson for inkling-ix |
|---|---|---|
| FlashProve (anthropics, Lean, Apache-2.0, unmaintained) | Zero-knowledge proof that a reply is close to committed weights. The score is proved over a rounded form of the model; what the score means is measured. | Same split as our exactness ladder: prove the exact part, measure the closeness. |
| TensorLean (Lean 4, Apache-2.0, arXiv 2612.05654) | Verifies NVIDIA PTX kernels: race freedom, termination, real-number correctness via SMT, inferred floating-point round-off bounds. 2,078 kernel instances, 1,180 proved, 72 bugs found. | Template for our kernel proofs. PTX only, so Metal needs its own semantics. |
| Paras Chopra's Metal post (Lean-checked rewrites, 42.48 → 81.37 tok/s) | Not readable from here. | Unverified. Read before citing. |
| Rattle (anthropics, research, unmaintained) | Verified Rust-like language with a formal x86 + Linux model in Lean. | Precedent for modelling the machine itself; x86 only, not usable for host code on this Mac. |
| msccl-tools (Microsoft, MIT) | DSL plus synthesis of the best communication schedule per hardware topology and data size. | Same pattern as our length-aware plan table. |
| SOLAR (NVIDIA, Apache-2.0) | Speed-of-light roofline from an Einsum graph with a per-architecture performance model; numeric agreement, counting and hardware model treated as three separate checks. | Adopt the three-check rule in spec/05. |

## Joint model × hardware modelling (summary)
- Model side is exact: bytes, FLOPs, reduction order and barriers per op come from the 48-visit graph.
- Hardware side is a calibrated simulation from measurements (bandwidth curve, matrix peaks, latencies, rounding behaviour, contention), not a circuit model.
- Search: choose placement and schedule per op, simulate the critical path with shared-bandwidth contention, prune, confirm the top candidates with real runs.
- Exact mode allows only placements bit-identical to the spec: GPU and SME2 (fp32, fp16→fp32; bf16 only with a round-to-odd cspec entry), never the NPU.
- Limits: GPU internals undocumented; contention must be measured; results tied to macOS build and Metal compiler; realistic target is rankings within ±10%.
- Expected outcome: decode stays a GPU memory-read problem; wins are in prefill, drafting, overlap and scheduling.
