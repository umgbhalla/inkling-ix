# ENGINE-ATTENTION-BARRIER — engine head fingerprint/fallback, attention + barrier fusions [M]

Date: 2026-12-22. Owner: ix-metal. Worktree branch `pk/E-ATTN` on `1decc5c`.
Files changed: `engine/Engine.swift` (head table fingerprint/fallback, fused attention/wo dispatch),
`engine/Weights.swift` (shape accessor), `engine/kernels/attention.metal` (fused `attention_all`,
`wo_conv`), `ref/ixref/head_screen.py` (fingerprint in meta). No other engine files touched.

## 1. Head-table fingerprint + safe fallback [M]
- `ref/ixref/head_screen.py` `unembed_fingerprint(raw, rows)`: SHA256 over
  `(rows_total, D, rows)` LE u32s + `"BF16"` + 8 x 4 KiB samples at `i*total/8` + last 4 KiB of
  the full unembed tensor bytes; stored in `meta.json` as `unembed_fingerprint` (official table:
  `84110ecc853a7b721c4ec16e41014815f65cdd56a8f314dbde9fd2c954be0008`).
- `Engine.swift` computes the same SHA256 (CryptoKit) over the mapped safetensors unembed bytes:
  - **Wrong model / tampered table**: refuses to start, exit 1, zero tokens emitted:
    `BAD_RC=1`, stderr `ERROR: head table fingerprint mismatch (wrong model?); rebuild with engine/build_head.py MODEL`.
    Clean run `METAL-perf2-engine-fp-mismatch` (clean=1).
  - **Missing table**: warns `warning: head table missing; using full head` and falls back to the
    original `gemv(unembed)+argmax` path; `MISSING_RC=0 IDS_DIFF=0` (128/128 IDs match the screen
    path), 57.8 tok/s vs 61.8-62.0 tok/s with the 5-bit head. Clean run
    `METAL-perf2-engine-fp-missing` (clean=1).
  - Shape/dtype mismatch or missing table file with meta present also refuses with a clear error.

## 2. Attention + barrier fusions [M]
- `attention_all`: fuses `kv_store` + `query` + `attention` into one 24-threadgroup x 256-thread
  kernel (computes KV row/short-conv, q clip/norm, rel bias into shared `biasS`, score/shared
  softmax; keeps bf rounding and simd reduction order identical; writes q cache for trace
  identity). Saves **2 kernel launches + 1 buffer barrier per visit** (48 visits/token).
- `wo_conv`: fuses `wo_ud.weight` gemv (same `ushort2`/`float2` 32-lane order) + `conv_static`;
  saves **1 kernel launch + 1 barrier per visit**.
- **Bit-identical model outputs**: full 26-token trace of fused vs base `1decc5c` is byte-identical
  (`TRACE_IDENTICAL=0`, including q/attn/moe/F/y/k/v/ids), and all 128 greedy IDs match.
  Clean run `METAL-perf2-engine-fused-trace`.
- Clean A/B decode (`METAL-perf2-engine-ab2`, 128 tokens, same input):
  - base `1decc5c`: 61.8 / 61.7 tok/s, 16.15 / 16.21 ms GPU/token
  - fused: **62.0 / 62.0 tok/s, 16.14 / 16.13 ms GPU/token** (~+0.3% tok/s, -0.05 ms/token)
  - final fused clean: 61.8 / 61.8 tok/s, 16.16 / 16.17 ms.
- Profile (`METAL-perf2-engine-fused-profile2`): `attention_all` 1.094 ms (48 x 22.8 us) vs base
  `kv_store+query` 0.509 + `attention` 0.508 = 1.017 ms; `wo_conv` 1.551 ms vs base `wo_ud` 1.528
  + `conv_static` ~0.17 ms. Net kernel time ~same; removing 96 barriers/token gave only ~0.05 ms
  because remaining stages are genuine dependencies (barrier latency mostly hides under work).

## 3. Barrier cost measurement (`probes/metal-undoc/barrier_cost.swift`, `fence_order.swift`) [M]
- Microbench (800 dispatches, concurrent encoder): no barrier 0.38 us/dispatch; `memoryBarrier`
  3.42 us (+3.03 us); `memoryBarrier(resources:)` 3.47 us; `updateFence`/`waitForFence` 0.39 us
  but **does not order dispatches inside one concurrent encoder** (`fence_order`: mode 2 fences
  1998/2000 stale reads, memoryBarrier 0/2000 stale). So global barrier is required per real
  stage dependency; fences are only safe across encoders.
- Engine has ~19 stages/visit x 48 = ~922 stages/token before fusions (~826 after), but most are
  true write->read chains. Remaining fusion/overlap candidates:
  1. `attn_res -> rms_norm` when no control intervenes: fuse output norm into attn_res shared
     reduction (saves 1 barrier + u write/read on ~24-? no-bank visits; ix-lean area).
  2. `pair_norm -> controller_down -> controller_up` and `controller_up -> norm`: only first
     pair is a genuine all-to-all dependency; fusing controller_up+norm saves barrier per banked
     visit (ix-lean area).
  3. `swiglu -> quant_nvfp4(act)` and `expert w13 -> swiglu`: fuse activation write/read and
     barrier per visit (ix-astra/ix-lean moe area).
  4. `gate gemv -> route` (route needs all 128 logits; cross-threadgroup, keep barrier) and
     `route -> expert` (ids dependency) cannot fuse without grid sync.
  5. `kv_store/query/attention` and `wo_ud/conv_static` are now fused; `epilogue` already fuses
     expert-sum + conv + residual.
- Verdict: attention+barrier fusions are safe (bit-identical) and reduce launches/barriers but
  only ~0.3% at 128-token context; further gains need cross-owner fusions above or splitting
  independent work across streams (next-token command-buffer overlap already exists in main.swift).
