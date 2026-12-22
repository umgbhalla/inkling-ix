# 10. Behaviour

**Planned, not built.** The commands that exist today are listed in [engine/main.swift](../engine/main.swift). The engine is greedy only: no temperature or seed.

## CLI
| Command | Behaviour |
|---|---|
| `ix run --prompt <text|file> [--max-tokens N] [--stop S] [--temp T] [--seed S] [--mode exact|fast:<knobs>]` | Plain completion (Base model, no chat template). Default mode exact, temperature 1.0 as in generation_config. |
| `ix probe [--only P-BW,...]` | Runs probes, writes machine.json |
| `ix bench --grid <name> [--baseline B2]` | Speed + accuracy grid, writes report + manifests |
| `ix capture --sites <spec> --prompts <file>` | Capture plan, writes run store |
| `ix patch --term <hookir> --clean <run> --corrupt <run>` | Intervention runs |
| `ix search --budget <kl>` | Joint search, writes plan table + Pareto front |
| `ix verify` | Runs bitwise vector suite + `lake build` + Anneal receipts; prints the ladder status of the build |
| `ix replay <manifest>` | Bitwise replay; fails loudly on fingerprint mismatch |

## Defaults
- Exact mode. FAST must be requested with each lossy knob named.
- Every run writes a manifest (contract key, plan id, seed, prompt hash, mode, ladder labels).
- Machine fingerprint checked at start; mismatch disables bit-exact claims and suggests `ix probe`.

## Errors
- Never silently fall back to a different numeric path. If a kernel variant is missing, fail with the variant name.
- NaN/Inf or range-theorem violation in monitor plan: stop generation, write the offending sites, exit non-zero.
- Memory budget exceeded by a plan: refuse before running, print the budget table.

## Python (ix-py)
`model = ix.load()`, `model.generate(...)`, `with model.trace(prompts) as t: t.capture("visit[30].mlp.out")`, `t.patch(...)`, results as numpy arrays memory-mapped from the run store.
