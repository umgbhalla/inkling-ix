# ENGINE-EXPERT-SHX — shared-x cache in expert_nvfp4: tested, rejected [M]

Date: 2026-12-22. Owner: ix-metal. Branch `pk/E-PERF-NEXT` on `583449b`.

## Experiment
- `expert_nvfp4` processes 4 output rows per 32-thread threadgroup that all share one input x
  row (`float4` vector, 9 KB for cols=2304, 4.5 KB for cols=1152). Tried copying x once per
  threadgroup into `threadgroup float4 xs[576]` and reading x from shared in the main loop
  (same per-lane accumulation order, values identical). No Engine.swift change.
- Gate: full 26-token trace **byte-identical** (`TRACE_IDENTICAL=0`,
  `METAL-perf2-engine-shx-trace`); 128/128 IDs match.

## Result: much slower, rejected [M]
- Clean paired A/B (`METAL-perf2-engine-shx-ab3`, BASE/NEW/NEW/BASE, clean=1):
  - base `583449b`: 65.6 / 65.4 tok/s, 15.22 / 15.27 ms GPU/token
  - shared-x: **52.2 / 52.2 tok/s, 19.13 / 19.14 ms GPU/token** (-13.4 tok/s, +3.9 ms/token)
- Profile (`METAL-perf2-engine-shx-profile`): `expert_nvfp4` **3.972 -> 7.866 ms** (88 stages);
  `expert_mxfp8` 0.576 ms (unchanged).
- Cause: 9 KB threadgroup shared memory per group reduces active threadgroups/warps per core,
  killing memory-latency hiding; the 32-thread x copy loop + barrier also adds work. The existing
  warp-level same-address x loads already coalesce/broadcast from L1/L2. Reverted; no code change.

## Notes
- One earlier paired run happened during a transient system-wide GPU slowdown (both base and new
  ~2x slower, ~30 ms/token); a short sanity rerun recovered to 65.6 tok/s, and only the recovered
  clean A/B (`shx-ab3`) is used above. Current best remains `583449b` (~65.8 tok/s).
