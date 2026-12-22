# ENGINE-ATTN-NORM — fused attn_res + rms_norm for no-bank visits [M]

Date: 2026-12-22. Owner: ix-metal. Branch `pk/E-ATTN-NORM` from `16cfb44` (origin/main).
Files changed: `engine/kernels/stream.metal` (new `attn_res_norm`), `engine/Engine.swift`
(use it for the no-bank single-query paths only). No controller/query/attention changes.

## What is fused
- `attn_res_norm` (768 threads, one threadgroup): computes the single-query attn_res output
  exactly as `attn_res` (same float3 source loads, `float4` simd sums, q/48 normalization,
  softmax weighting) into threadgroup shared `uS[2304]`; then threads 0..255 redo `rms_norm`'s
  exact sum order (`c = tid; c < H; c += 256`, 8 simdgroups, `partN[0..7]`) and write
  `bf(uS[c] * rst * widen(w[c]))` to the output buffer. No global `u` write/read, one norm kernel
  launch and one buffer barrier removed.
- Applied at 44 no-bank sites per token: pre-attention single-query input (19 visits), MoE input
  (24 visits), final head RMSN (1 visit). Bank/global/3-stream visits keep the existing kernels.

## Gate: exact equivalence [M]
- 128/128 greedy IDs identical to base `16cfb44` (clean run `METAL-perf2-engine-norm-new`
  vs baseline ids; `IDS_MATCH_BASE`).
- Full 26-token trace byte-identical to base `16cfb44` (`TRACE_IDENTICAL=0`, clean run
  `METAL-perf2-engine-norm-trace`): q/attn/moe/F/y/k/v/ids all match; `engine/check.py` and
  `engine/loss.py` therefore unchanged from base (final y err 0.8091, loss 1.1169 vs ref 1.1144).

## Clean A/B decode (128 tokens, t1.ids, `METAL-perf2-engine-norm-ab-clean`, clean=1) [M]
| build | tok/s | ms wall | ms GPU/token |
|---|---:|---:|---:|
| base `16cfb44` | 62.6 / 62.5 | 15.97 / 16.01 | 15.96 / 15.99 |
| **fused attn_res_norm** | **63.5 / 63.5** | 15.75 / 15.76 | **15.73 / 15.72** |

- **+1.0 tok/s (+1.6%)**, **-0.25 ms/token GPU**; consistent across interleaved BASE/NEW/NEW/BASE.
- Profile (`METAL-perf2-engine-norm-profile`): `rms_norm` stages 98 -> 54, `attn_res` 96 -> 52,
  new `attn_res_norm` 44 x 14.3 us = 0.628 ms (vs the replaced 44 x ~19.6 us = ~0.86 ms).
  Remaining 54 norm stages are bank/control + multi-stream paths (controller_up+norm candidate).

## Notes / remaining
- Earlier `16cfb44` also added head-table fingerprint/fallback and the bit-identical
  `attention_all`/`wo_conv` fusions (`ENGINE-ATTENTION-BARRIER.md`).
- Next documented candidates: `controller_up+norm` (bank visits / 3-stream norms), and
  `swiglu+quant_nvfp4(act)` / `expert w13+swiglu` (moe ownership).
