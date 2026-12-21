# 12. Agent swarm operation

The build is done by a swarm of agents working packets (spec/11) in parallel worktrees.

## Roles

| Role | Does | Never does |
|---|---|---|
| Coordinator | Keeps packets/BOARD.md current, releases packets whose contracts are frozen, assigns, merges integration branches | Writes packet code |
| Builder | Claims one packet, builds it on `pk/<id>`, proves acceptance in isolation | Touches other modules or contracts |
| Reviewer (readability) | Checks the file reads against refmath | Approves its own packet |
| Reviewer (exactness) | Hunts rounding-order / dtype / tree changes | — |
| Red team | Tries to pass acceptance with wrong code; strengthens tests | Weakens tests |
| Integrator | Wires finished packets on `int/<name>` | Adds new math |
| Prover | Theorem packets in lean/ | Adds axioms |

## Packet lifecycle

~~~text
draft ──▶ ready (contracts frozen) ──▶ claimed ──▶ built ──▶ reviewed ──▶ merged
                                         │            │          │
                                         └─ blocked ◀─┴─ rejected ┘ (note says why)
~~~

## Claim protocol (no central lock needed)
1. Pick a `ready` packet from packets/BOARD.md whose dependencies are all `merged`.
2. Claim by pushing branch `pk/<id>` with one commit setting the card's `status: claimed` and `owner`. If the push fails because the branch exists, pick another.
3. Stale claim: no commit for 24 h → coordinator may reset to `ready`.

## Merge gate (all automatic, run by `ix verify --packet <id>`)
- builds with mbx; clippy clean
- card acceptance passes; output attached to the PR
- golden vectors bitwise (for L1 packets)
- `lake build` sorry-free for linked theorems
- contract versions match main
- two reviews: readability + exactness (different agents from the builder)

## Concurrency limits
- Builders bounded by machine: Metal kernel packets that benchmark need the GPU alone. Benchmark runs take a GPU lease (one at a time); build-and-bitwise-test can run in parallel.
- Heavy jobs (full-model reference runs, 19.5 GB loads) take a memory lease; at most 2 at once on 64 GB.

## Waves
- **Wave 0 (serial):** contract packets C-*. Everything else waits.
- **Wave 1 (parallel):** T-NUM, T-SPEC, T-WEIGHTS, T-TOK, T-METAL, T-HW probes, T-BENCH B2 baselines, T-PRIV read-only discovery.
- **Wave 2 (parallel):** T-REF ops → full forward → C-VEC vectors.
- **Wave 3 (widest):** every T-KERN variant, every T-PROOF theorem, T-KV, T-INTERP ref side.
- **Wave 4:** T-MODEL, T-RUNTIME integration; then T-PLAN, T-SEARCH, T-INTERP engine side, T-TRACE.
