# ENGINE-ATTN-OPT — profile of merged main + attention_all micro-optimisation / wo_conv2 test [M]

Date: 2026-12-22. Owner: ix-metal. Branch `pk/E-ATTN-OPT` on `3bb3624` (origin/main).

## 1. Profile of merged main `3bb3624` (clean run `METAL-perf2-engine-edb-profile`) [M]
One profiled token, GPU stage totals (ms):
```
expert_nvfp4  3.960 (88 x 45.0 us)   dense q/k/v/gate gemvs 3.456 (40 x 86.4 us)
wo_conv       1.572 (48 x 32.8 us)   attention_all          1.103 (48 x 23.0 us)
head_screen   0.657 (1)               attn_res               0.648 (52 x 12.5 us)
attn_res_norm 0.630 (44)              expert_mxfp8           0.585 (8 x 73.1 us)
gate gemv+quant 0.466 (44)            rms_norm               0.392 (54 x 7.3 us)
quant_nvfp4   0.390 (44)              controller_up          0.314 (48 x 6.5 us)
route         0.306 (48)              pair_norm              0.291 (48 x 6.1 us)
```
Decode profile: 65.4 tok/s, 15.26 ms GPU/token. `attention_all` (ours) and `wo_conv` (ours)
are the largest non-bandwidth-ceiling stages.

## 2. attention_all micro-optimisation (kept, stage -4%, trace identical) [M]
- Phase 1 now runs KV conv/clip (threads 0..127) and Q clip (threads 128..255) in parallel
  instead of serially on threads 0..127. Same per-channel values and same simd reduction parts
  (Q parts reindexed sg-4 -> 0..3), so arithmetic is unchanged.
- rel/bias computation guarded by `tid <= min(pos,1023)`; previously all 256 threads computed
  `r[16]` even at short contexts (only threads owning a distance write `biasS`). Same bf/order.
- Gate: full 26-token trace **byte-identical** to `3bb3624` (`TRACE_IDENTICAL=0`,
  `METAL-perf2-engine-attnopt-trace`), 128/128 IDs.
- Profile: `attention_all` **1.103 -> 1.060 ms** (-3.9%, 22.1 us/visit); end-to-end paired A/B
  (`METAL-perf2-engine-attnopt-ab2`): base 65.7 / 66.1 tok/s (15.22 / 15.11 ms GPU) vs new
  65.6 / 66.0 tok/s (15.23 / 15.15 ms) — neutral within noise (~0.04 ms stage gain masked by
  whole-token variance). Kept as bit-identical stage improvement.

## 3. wo_conv two-channel variant (`wo_conv2`): neutral, rejected [M]
- `wo_conv2`: one 32-lane threadgroup computes two output channels, sharing each `x` load;
  same per-channel b-block order and lane-0 sequential reduction as `wo_conv`.
- Paired clean A/B (`METAL-perf2-engine-wo2-ab`, BASE/NEW/NEW/BASE):
  base 65.8 / 65.9 tok/s (15.19 / 15.16 ms) vs wo_conv2 65.8 / 65.9 tok/s (15.19 / 15.18 ms)
  — no gain (wo_conv is weight-bandwidth bound at ~437 GB/s; halving x L1 loads doesn't move it).
- Reverted; not adopted.
