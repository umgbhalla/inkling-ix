# ENGINE-MICRO-REJECTS — a27a9e2 reprofile + rejected micro-variants + harness hist-size fix [M]

Date: 2026-12-22. Owner: ix-metal. Base: `origin/main` `a27a9e2`.

## Reproduce profile (`METAL-perf2-engine-reprofile-a27`, clean=1)
- decode 31 tokens: **69.5 tok/s / 14.33 ms GPU**, stages 15.436 ms
- attention_all 0.848 ms (48x17.7us), attn_res 0.586 ms, attn_res_norm 0.468 ms,
  controller_up 0.356 ms, pair_norm 0.239 ms, epilogue 0.233 ms
- 1196-token prompt: **2.91 s**, final long-token attention_all **3.661 ms**
  (48x76.3us), stages 18.209 ms.

## Rejected micro-variants (all hash-equal, no reproducible gain)
- **epilogue 8-row sum unroll(full)**: neutral 1.002x / 1.011x (`METAL-perf2-epilogue-unroll-v2`);
  fixed a harness bug first (epilogue/history ring uses `PAST=32`, harness `hist` was 4*H floats
  -> OOB; corrected to 32*H in `epilogue_ab.swift`, hash now deterministic).
- **attention_all rel/bias fast path for activeDist<256** (explicit one-distance branch):
  0.953-0.992x at pos57/153/200/256, 0.982-0.989x long (`METAL-perf2-attn-rel-shortpath`).
- **attention_all V loops unroll8 (score loops stay4)**: pos57 0.909-0.952x, pos256 0.986-0.991x,
  pos512 1.004-1.010x, long noisy/mixed (`METAL-perf2-attn-vu8`); not adopted.
- **query rel/rscale float4/ushort4 loads**: 0.985-1.009x neutral (`METAL-perf2-query-relvec`).
- **query inner d-loop unroll4**: 0.840-0.899x slower (`METAL-perf2-query-d4`).
- **attn_res/norm loops unroll8 (from 4)**: res2 0.904-0.961x, res3 0.949-1.004x,
  norm 0.959-0.963x (`METAL-perf2-attnres-u8`); kept 4.
- **controller_up shared-memory h[64]**: hash equal but 0.878-0.930x slower
  (`METAL-perf2-controller-sharedh`).
- **prompt attention unroll16 (from 8)**: 0.945-1.008x neutral/slower
  (`METAL-perf2-prompt-attn-u16`); kept 8.

## Clean paired A/B attempt for a27a9e2 (`METAL-perf2-engine-a27-clean-ab`)
System dropped to ~30 tok/s (~2.3x slowdown) during the window; 3 ABBA passes were mixed:
pass1 BASE 30.7/28.9 vs NEW 29.1/30.2; pass2 BASE 30.5/30.2 vs NEW 29.5/30.3;
pass3 BASE 30.5/30.9 vs NEW 31.1/31.6. The clean reprofile above and the long
attention_all profile (4.407 -> 3.654 ms at identical 3.02 s prompt) remain the performance
evidence.

## Harness correction
`attention_long_ab.swift` and `attention_phase_ab.swift` allocated `khist`/`vhist` as
`4*H*4` bytes although the kernels use `PAST=32` ring slots. Fixed to `32*H*4` bytes.
Engine trace/state/profile gates are unaffected and independently validate all landed code;
future isolated runs use the corrected harness.
