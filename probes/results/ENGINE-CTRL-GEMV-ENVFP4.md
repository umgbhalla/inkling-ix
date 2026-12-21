# ENGINE-CTRL-GEMV-ENVFP4 — controller_up+norm / gemv4 / expert_nvfp4-dot tests [M]

Date: 2026-12-22. Owner: ix-metal. Branch `pk/E-CTRLNORM` on `0d7bc7b` (`origin/main`).
Gate: 128 greedy IDs and full 26-token trace byte-identity vs base `0d7bc7b`; clean ixprobe A/B.

## 1. controller_up + rms_norm fusion: rejected [M]
- Added `controller_up_norm` (stream.metal): one threadgroup of 1024 threads computes the exact
  controller_up output `(1-tanh(f)) d + tanh(g) m` into shared `uS[H]`, then threads 0..255
  reproduce rms_norm's exact sum order/output. Used for bank control outputs (3 streams pre-attn
  + 1 MoE input).
- 128/128 IDs matched base; **slower**:
  - clean paired A/B (`METAL-perf2-engine-ctrl-ab`, BASE/NEW/NEW/BASE):
    base 63.2 / 63.7 tok/s (15.80 / 15.71 ms GPU) vs fused 61.0 / 60.8 tok/s
    (16.36 / 16.41 ms GPU) = **-2.4 tok/s, +0.65 ms/token**.
  - Cause: controller_up originally uses 2304 threads = 9 threadgroups of 256; collapsing to one
    1024-thread threadgroup loses 9x core parallelism (same failure mode as swiglu+quant).
- Reverted; not adopted.

## 2. dense gemv `gemv4` (4 rows/threadgroup, 128 threads): neutral, rejected [M]
- Added `gemv4` in new `engine/kernels/gemv4.metal`, same per-lane loop and lane-0 sequential
  reduction as dense.metal `gemv`; Engine.gemv dispatches rows/4 groups x 128 threads for
  rows % 4 == 0 (all dense projections; 200058-row head fallback stays on old gemv).
- Full 26-token trace **byte-identical** to base (`TRACE_IDENTICAL=0`), 128/128 IDs match.
- Clean A/B (`METAL-perf2-engine-gemv4-ab`, BASE/NEW/NEW/BASE):
  base 63.2 / 63.6 tok/s (15.82 / 15.71 ms) vs gemv4 63.1 / 63.5 tok/s (15.82 / 15.73 ms) —
  **no repeatable gain**; dense weights are already at the read ceiling (as ix-astra found).
- Reverted; not adopted.

## 3. expert_nvfp4 E-NVFP4-DOT: independently verified + landed [M]
- Cherry-picked ix-astra's `2dd7b4d` onto `0d7bc7b` as `204372d` (direct register E2M1 decode,
  removes nibble table; same products/serial reduction order). Readability review: clear
  `e2m1_pair` comment/bit layout, no reassociation; same `part[64]` reduction.
- Clean A/B (`METAL-perf2-engine-envfp4dot-ab`, BASE/DOT/DOT/BASE):
  - base `0d7bc7b`: 63.3 / 63.5 tok/s, 15.79 / 15.73 ms GPU
  - **E-NVFP4-DOT**: **65.8 / 65.8 tok/s, 15.19 / 15.19 ms GPU = +2.4 tok/s (+3.8%), -0.55 ms**
  - Full 26-token trace **byte-identical** (`TRACE_IDENTICAL=0`), 128/128 IDs.
- Unroll tuning on top: `unroll_count(12)` gave 64.5/63.8 tok/s and `unroll_count(3)` 64.9/64.5
  tok/s vs 65.8 at the committed `unroll_count(6)`; kept 6 (both slower).
- Pushed to `origin/main`; expert_nvfp4 stage profile ~4.25 ms remains the largest stage but now
  ~0.57 ms lighter, trace-identical.
