# inkling-ix

Readable, bottom-up inference engine and interpretability microscope for
[thinkingmachines/Inkling-2-Mini-Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base),
overfit to one machine (Apple M4 Max, 64 GB), with Lean 4 proofs for every claim of exactness.

Status: specification. No engine code yet.

## Three promises

1. **Readable.** Every op reads like its equation. Small isolated crates. No file you cannot read in one sitting.
2. **Not a scam.** Every optimisation carries a label on the exactness ladder (spec/00-principles.md). Exact mode is proved and bit-tested against our own spec. Lossy modes are named, opt-in, and come with measured accuracy cost.
3. **A microscope.** Every value the model computes has a name, and can be captured, monitored or patched. Hooks cost nothing when off.

## Map

| File | What |
|---|---|
| [spec/00-principles.md](spec/00-principles.md) | Exactness ladder, readability rules, design laws |
| [spec/01-model.md](spec/01-model.md) | The model as math (points to refmath.md) |
| [spec/refmath.md](spec/refmath.md) | Full forward-pass equations from the SGLang reference |
| [spec/02-modules.md](spec/02-modules.md) | Every crate: purpose, API surface, invariants, proofs, tests |
| [spec/03-features.md](spec/03-features.md) | Feature catalogue with behaviour and acceptance checks |
| [spec/04-verification.md](spec/04-verification.md) | Theorems, what Lean proves, what Anneal proves, what is tested, TCB |
| [spec/05-hwmodel-search.md](spec/05-hwmodel-search.md) | Hardware model, cost model, joint hardware × model search |
| [spec/06-interp.md](spec/06-interp.md) | Sites, hooks, monitors, Goodfire reproduction and extensions |
| [spec/07-bench.md](spec/07-bench.md) | Baselines, metrics, length grid, reporting |
| [spec/08-apple-private.md](spec/08-apple-private.md) | Private Apple API research track (ANE, IOReport, AGX counters, SME2) |
| [spec/09-agent-prompts.md](spec/09-agent-prompts.md) | Prompts for agents building each module |
| [spec/10-behaviour.md](spec/10-behaviour.md) | CLI / API behaviour, errors, defaults |
| [spec/11-parallel-build.md](spec/11-parallel-build.md) | Design levels, contracts, packets, tracks, branches |
| [spec/12-swarm.md](spec/12-swarm.md) | Agent swarm roles, claim protocol, merge gate, waves |
| [spec/13-research-gaps.md](spec/13-research-gaps.md) | What is NOT properly researched yet (read before trusting any number) |
- spec/14-attention.md — FlashAttention 1/2/3/4 mapped to Inkling + M4 Max; attention shortcuts
- spec/15-perf-search.md — self-improving search for max prefill/decode across token ranges
- spec/16-formal-system.md — end-to-end correctness theorem, proof chain, trusted base
- spec/17-strategy.md — weight format, lossless compression, drafters, build order
- ref/README.md — readable CPU reference that runs the official weights
- probes/results/REAL-ACTIVATIONS.md — which ideas survive on real activations
- spec/18-moonshots.md — certified head, zero-skip experts, bit-identical speculation, copy mode
| [packets/BOARD.md](packets/BOARD.md) | Packet board |
| [docs/research/PLAN_FINAL.md](docs/research/PLAN_FINAL.md) | Research-workflow master plan (contains a timeline; reference only) |
| [docs/research/notes/metal-undoc.md](docs/research/notes/metal-undoc.md)
| [docs/research/notes/metal-perf2.md](docs/research/notes/metal-perf2.md) | Metal PERF2: cooperative fusion, Metal 4 ring, exact tax, mmap, bf16/int4 runtime | | Metal undocumented-feature notes and measured gains (evidence: probes/results/METAL-UNDOC.md) |
| [refsrc/](refsrc/) | Vendored SGLang Inkling2 reference sources (Apache-2.0) |
