# 11. Multi-level design for parallel build

The system is cut so that many agents (or people) can build fragments at once, on separate branches,
and the fragments fit together without negotiation. The trick: **freeze contracts first, then every fragment
is tested in isolation against golden vectors, never against another unfinished fragment.**

## Design levels

~~~text
L1 system      the promises: ladder, readability, microscope            spec/00
L2 subsystem   correctness core · speed core · runtime · planner/search
               · interp · hardware · proofs · private-apple             spec/02 layers
L3 module      one crate (ix-*) or one Lean namespace                   spec/02
L4 packet      one buildable fragment: one op, one probe, one theorem,
               one feature. Fits one branch, one agent, one review      this file
~~~

A packet never spans two modules unless it is a contract packet.

## Contracts (frozen before parallel work starts)

| Id | Contract | Format | Owner module |
|---|---|---|---|
| C-STRUCT | 48-visit graph, slot maps, site table | JSON emitted by lean/Emit, embedded by ix-spec | ix-spec |
| C-TENSOR | tensor names, dtypes, shapes, packed layout | TOML | ix-weights |
| C-NUM | every rounding point and scalar op (cspec) | `cspec/ops.toml` | ix-numerics |
| C-OP | per-op signature: inputs, outputs, shapes, site ids, refmath eq. number | one TOML entry per op in `contracts/ops/` | ix-kernels / ix-ref |
| C-VEC | golden vector file format: inputs + expected outputs per op, per profile | safetensors + manifest | ix-ref |
| C-PLAN | plan schema: variants, chunk, dtypes, hooks, spec depth | JSON schema | ix-plan |
| C-HOOK | HookIR term grammar | s-expression grammar + JSON | ix-interp |
| C-MANIFEST | run manifest + contract key | JSON schema | ix-trace |
| C-MACHINE | machine.json schema | JSON schema | ix-hwmodel |

Changing a frozen contract is its own packet (`C-*` change), reviewed alone, and bumps a version every dependant checks.

## Golden vectors: what makes fragments independent

~~~text
ix-ref (CPU, X64 + C) ──▶ vectors/<op>/<case>.safetensors   (real activations from real prompts + edge cases)
                               │
           ┌───────────────────┼───────────────────┐
           ▼                   ▼                   ▼
   kernel packet A      kernel packet B      Lean packet (Float64 instance #eval check)
   bitwise vs vectors   bitwise vs vectors   spec agrees with vectors
~~~

A kernel packet needs only: C-NUM, its C-OP entry, its vectors. Nothing else from the engine.

## Tracks

| Track | Packets (examples) | Depends on contracts |
|---|---|---|
| T-SPEC | lean Spec.Model, Emit, ix-spec embed | — |
| T-NUM | cspec table, generators, FP4/FP8 decode, polynomials | — |
| T-WEIGHTS | mmap loader, validator, repack, hashes | C-TENSOR |
| T-TOK | tokenizer + parity | — |
| T-REF | one packet per refmath file (embed, attnres, controllers, sconv, clip, relbias, attention, gate_sink, router, experts, softcap, unembed), then full forward, then vectors | C-NUM, C-OP, C-STRUCT |
| T-METAL | ix-metal device, buffers, archives, timestamps | — |
| T-KERN | one packet per kernel × variant (decode M=1, batch M≤8, prefill) | C-NUM, C-OP, C-VEC |
| T-KV | rings, paged global, conv state, rollback, SSD tier | C-STRUCT |
| T-MODEL | visit-graph executor | C-STRUCT, C-OP, kernels behind C-OP |
| T-RUNTIME | sampler, batching, prefill, spec decode, drafters | C-PLAN |
| T-HW | one packet per probe; cost model | C-MACHINE |
| T-PLAN | planner, search, autotune | C-PLAN, C-MACHINE |
| T-INTERP | sites, HookIR compiler, lenses, decomposition, monitor | C-HOOK, C-STRUCT |
| T-TRACE | capture store, manifests, replay, Perfetto | C-MANIFEST |
| T-PROOF | one packet per theorem | C-STRUCT, C-NUM |
| T-ANNEAL | trial, then one packet per verified function | function signatures |
| T-BENCH | baselines B2/B3 harness, grids, reports | C-MANIFEST |
| T-PRIV | one packet per private-API experiment | C-MACHINE |

## Packet card (every packet has one, in `packets/<id>.md`)

~~~text
id:           K-ATT-L-DEC          (track prefix + name + variant)
level:        L4
module:       ix-kernels
depends:      C-NUM v1, C-OP attention_local v1, C-VEC attention_local v1
produces:     kernels/attention_local_dec.metal + ref twin binding + tests
ladder:       L1 (bit-exact to ix-ref C)
proof link:   A1, A2, S2
acceptance:   bitwise on all vectors; perf within 20% of cost-model bound; readability review
branch:       pk/K-ATT-L-DEC
~~~

## Branch, worktree and merge rules

- One packet = one branch `pk/<id>` = one git worktree. mbx shares compiled crates across worktrees.
- Contract packets branch `ct/<id>`; merged before dependants start.
- A packet may merge when its acceptance passes in isolation: tests, bitwise vectors, `lake build` for its theorems, doc labels.
- Integration packets (`int/<name>`) wire finished packets together; they add no new math.
- main is always green: every commit builds, all merged vectors pass bitwise.
- Correlation: commits reference the packet id; packet cards link the PR; contract versions are checked at build time so a stale fragment fails fast instead of merging wrong.

## Dependency DAG (top)

~~~text
C-NUM ─┬─▶ T-NUM ───────────────┐
C-STRUCT ─▶ T-SPEC ─────────────┤
C-TENSOR ─▶ T-WEIGHTS ──────────┼─▶ T-REF ─▶ C-VEC ─┬─▶ T-KERN (×N parallel) ─┐
C-OP ───────────────────────────┘                   ├─▶ T-PROOF (×N parallel) │
                                                    └─▶ T-INTERP ref side     │
T-METAL ───────────────────────────────────────────────────────────────────────┼─▶ T-MODEL ─▶ T-RUNTIME ─▶ T-PLAN
C-MACHINE ─▶ T-HW (×N probes) ─────────────────────────────────────────────────┘                   ▲
C-HOOK ─▶ T-INTERP ─────────────────────────────────────────────────────────────────────────────────┘
T-BENCH B2 baselines: start immediately, no dependencies
T-PRIV experiments: start immediately, quarantined
~~~

Widest parallel point: after C-VEC lands, every kernel, every theorem and every probe is an independent packet.
