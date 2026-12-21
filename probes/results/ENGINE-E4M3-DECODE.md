# ENGINE-E4M3-DECODE — bit-level E4M3 scale decode in experts: tested, rejected [M]

Date: 2026-12-22. Owner: ix-metal. Branch `pk/E-PROFILE-OPT` on `521c2e0`.

## Experiment
- Replaced the 256-entry global `fp8Table` lookup in `expert_nvfp4` (block scales) and
  `expert_mxfp8` (weight bytes) with an in-register `e4m3_bits(b)` decoder:
  normal `as_type<float>((b&0x80)<<24 | (e+120)<<23 | (m&7)<<20)`, subnormal
  `float(m)*2^-9` with sign (preserves signed zero). Exhaustively verified all 256 byte values
  bit-identical to the table (`E4M3_BIT_EXACT all 256`).
- Full 26-token trace **byte-identical** (`TRACE_IDENTICAL=0`, `METAL-perf2-engine-e4m3-trace`),
  128/128 IDs match.

## Result: slower, rejected
- Clean paired A/B (`METAL-perf2-engine-e4m3-ab`, BASE/NEW/NEW/BASE):
  - base `521c2e0`: 65.2 / 65.7 tok/s, 15.33 / 15.19 ms GPU/token
  - e4m3-bits: **63.7 / 63.8 tok/s, 15.70 / 15.64 ms GPU/token** (-1.4 tok/s, +0.4 ms)
- Profile (`METAL-perf2-engine-e4m3-profile`):
  - `expert_nvfp4`: 3.96 -> **4.124 ms** (+0.16 ms)
  - `expert_mxfp8`: 0.585 -> **0.855 ms** (+0.27 ms)
- Cause: the table loads hit L1/constant cache and cost one instruction; per-byte bit decoding
  (branch for subnormal + float construction) adds ALU/branch pressure and hurts both expert
  kernels. Reverted; no engine source change in this commit.

## Current best
- `521c2e0` on origin/main (~65.8 tok/s, decode 15.19 ms GPU/token); all retained engine changes
  are bit-identical to reference traces.
