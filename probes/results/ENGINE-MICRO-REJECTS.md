# ENGINE-MICRO-REJECTS — 2fbf534 reprofile + rejected micro-variants + harness hist-size fix [M]

Date: 2026-12-22. Owner: ix-metal. Base: `origin/main` `2fbf534`.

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

## Clean paired A/B attempt for 2fbf534 (`METAL-perf2-engine-a27-clean-ab`)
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

## 40edc76 verification + second rejection batch [M]

Rebuilt fresh worktree from `origin/main` `40edc76` (includes `3f91c81` speculation/drafter merges):
- Clean reprofile (`METAL-perf2-engine-reprofile-b33`): decode **69.5 tok/s / 14.33 ms GPU**,
  stages 15.436 ms; attention_all **0.783 ms** (48x16.3us), attn_res 0.558 ms,
  attn_res_norm 0.434 ms, controller_up 0.347 ms, pair_norm 0.232 ms, epilogue 0.229 ms.
  Long prompt 1196 tokens: 3.21 s, final long-token attention_all 4.055 ms.
- Gates (`METAL-perf2-engine-b33-gate`): `engine/check.py` final y error **0.7282**;
  `engine/loss.py` engine **1.1171** vs ref **1.1144** nats, top-1 0.840, same top token
  1.000, KL 0.00318; `IX_CHUNK=1` vs default chunk `ix state` for 300-token prompt
  byte-identical (`STATE_CHUNK_IDENTICAL=0`); 128 greedy IDs match expected gate prefix;
  1208-token state (242,230,276 B) and 8-token long decode output generated.
- Clean paired A/B for `2fbf534` vs `79e1fd6` retried (`METAL-perf2-engine-a27-clean-ab2`):
  system was severely throttled (25-37 tok/s vs normal ~69), 3 ABBA passes; BASE avg 31.7 vs
  NEW 32.2 tok/s, GPU 32.0 vs 31.5 ms; relative positive in two later passes but not a clean
  window; do not use as primary evidence.

### New rejected hash-equal variants (corrected PAST=32 harnesses)
- `query` r-compute/scale loops unroll_count(4): pos384 0.959-0.961x, pos900 0.975-0.982x,
  pos1100 0.984-1.007x (`METAL-perf2-query-relu4`); not adopted.
- `attention_all` phase1 local `kw`/`vw` ushort4 vector loads + hoisted local/global taps:
  pos57 1.024-1.027x, pos512 1.001-1.002x, pos1200 local 1.000x (one noisy 0.530x sample),
  global 0.961-1.005x (`METAL-perf2-attn-phase1-vec`); mixed/neutral, not adopted.
- `attention_all`/prompt attention V-load-before-exp prefetch: decode 0.997-1.015x (one noisy
  0.754x), prompt 0.986-0.994x and 0.820-0.993x (`METAL-perf2-attn-vprefetch`); neutral/slower,
  not adopted.

## ac42ecb reprofile + shuffle source-sum rejection [M]

Fresh worktree from `origin/main` `ac42ecb` (includes prompt 430 tok/s host merge):
- decode 31 tokens: **69.8 tok/s / 14.26 ms GPU**, stages 15.176 ms;
  attention_all 0.779 ms (48x16.2us), attn_res 0.555 ms, attn_res_norm 0.453 ms,
  controller_up 0.344 ms, pair_norm 0.224 ms, epilogue 0.216 ms
  (`METAL-perf2-engine-reprofile-87d`).
- `engine/check.py` final y error 0.7282; `engine/loss.py` 1.1171 vs ref 1.1144 nats,
  top-1 0.840, same top token 1.000, KL 0.00318.
- Rejected: warp-`simd_shuffle` source-sum broadcast with lane-0 exp (removes one barrier
  from attn_res/attn_res_norm): hash-equal but res2 0.913-0.992x, res3 0.943-0.955x,
  norm 1.032-1.035x (`METAL-perf2-attnres-shums`); net negative, kept shared rS/eS.

## 55f2410 fresh reprofile + gate + query shared-r rejection [M]

Fresh worktree from `origin/main` `55f2410` (includes prompt-430 host merge and Lean/doc merges):
- decode 31 tokens: **68.7 tok/s / 14.49 ms GPU**, stages 15.218 ms; attention_all 0.764 ms
  (48x15.9us), attn_res 0.546 ms, attn_res_norm 0.423 ms, controller_up 0.347 ms,
  pair_norm 0.224 ms, epilogue 0.195 ms (`METAL-perf2-engine-reprofile-cur`).
- long prompt 1196 tokens: **2.85 s**, final long-token attention_all **3.615 ms** (48x75.3us),
  stages 18.053 ms.
- gates (`METAL-perf2-engine-5f4-gate`): clean run 69.2 tok/s / 14.44 ms; `IX_CHUNK=1` vs
  default `ix state` for 300-token prompt byte-identical (`STATE_CHUNK_IDENTICAL=0`);
  `engine/check.py` final y error 0.7282; `engine/loss.py` 1.1171 vs ref 1.1144 nats, top-1
  0.840, same top token 1.000, KL 0.00318; 128-ID output 801 bytes matches gate prefix.
- rejected: `query` r[16] computed once in tid0 into shared rS[16] (reusing the existing q
  barrier, no extra barrier): hash-equal but pos384 0.797-0.877x (serial tid0 work dominates
  at short), pos900 0.993-0.997x, pos1100 0.997-1.008x (`METAL-perf2-query-sharedr`);
  not adopted.

## 93596bc reprofile + query tau-split rejection [M]

Fresh worktree from `origin/main` `93596bc` (newer Lean/docs only):
- decode 31 tokens: **68.7 tok/s / 14.51 ms GPU**, stages 15.385 ms; attention_all
  0.782 ms, attn_res 0.542 ms, attn_res_norm 0.440 ms, controller_up 0.350 ms,
  pair_norm 0.230 ms, epilogue 0.198 ms (`METAL-perf2-engine-reprofile-tau`).
- rejected hash-equal `query` tau-branch split (separate bf scale loops for tau==0 vs tau>0):
  pos384 1.060x / 0.893x, pos900 0.998x / 1.004x, pos1100 0.963x / 1.004x
  (`METAL-perf2-query-tausplit`); neutral/mixed, kept original loop.

## f3efea6 reprofile + prompt-attention mixed unroll rejection [M]

Fresh worktree `f3efea6`:
- decode 31 tokens: **69.4 tok/s / 14.35 ms GPU**, stages 15.208 ms; attention_all
  0.800 ms, attn_res 0.547 ms, attn_res_norm 0.452 ms, controller_up **0.292 ms**
  (down from 0.356 in earlier baselines), pair_norm 0.228 ms, epilogue 0.221 ms
  (`METAL-perf2-engine-reprofile-27a`).
- long prompt 1196 tokens: **2.77 s**, final long-token attention_all 3.642 ms.
- rejected prompt attention mixed unrolls: score loops u4 / V loops u8 (A: local 1.026/0.999x,
  1.004/0.994x; global 0.996/1.000x, 0.996/1.006x), score u8 / V loops u4 (B: 0.932-0.972x
  across positions) (`METAL-perf2-prompt-attn-mixed-unroll`); kept u8 all five loops.

## 2206481 reprofile + controller u6/u12 rejection [M]

Fresh worktree `2206481`: decode 31 tokens **68.7 tok/s / 14.50 ms GPU**, stages 15.431 ms;
attention_all 0.793 ms, attn_res 0.545 ms, attn_res_norm 0.443 ms, controller_up 0.298 ms,
pair_norm 0.233 ms, epilogue 0.210 ms (`METAL-perf2-engine-reprofile-2e6`).
Rejected controller_up load-loop unroll variants vs u8: u6 0.944-0.949x slower; u12
1.004-1.047x mixed (`METAL-perf2-controller-u6-u12`, hash-equal); kept u8.

## 709396e reprofile + rel inner-loop partial-unroll rejection [M]

Fresh worktree `709396e`: decode 31 tokens **68.5 tok/s / 14.56 ms GPU**, stages 15.198 ms;
attention_all 0.803 ms, attn_res 0.561 ms, attn_res_norm 0.438 ms, controller_up 0.295 ms,
pair_norm 0.228 ms, epilogue 0.229 ms (`METAL-perf2-engine-reprofile-724`).
Rejected attention_all rel 16-term inner loop partial unroll (full unroll is best):
u8 0.816-0.879x and u4 0.639-0.878x slower across pos57/512/1200 local/global
(`METAL-perf2-attn-reldu`, hash-out equal); kept `unroll(full)`.

## 461df86 reprofile + attn_res inner-sum unroll variants rejected [M]

Fresh worktree `461df86`: decode 31 tokens **69.9 tok/s / 14.25 ms GPU**, stages 15.348 ms;
attention_all 0.836 ms, attn_res 0.563 ms, attn_res_norm 0.477 ms, controller_up 0.295 ms,
epilogue 0.254 ms, pair_norm 0.235 ms (`METAL-perf2-engine-reprofile-349`).
Gate: clean 68.8 tok/s/14.51ms trace; `STATE_CHUNK_IDENTICAL=0` (IX_CHUNK=1 vs default,
300-token prompt); `check.py` final y error 0.7282; `loss.py` 1.1171 vs ref 1.1144 nats,
top-1 0.840, same top token 1.000, KL 0.00318; 128-ID output 801 bytes.
Rejected hash-equal attn_res/attn_res_norm inner 24-part sum partial unrolls:
norm sum u8 0.971-0.982x norm, u4 0.959-0.960x norm (`METAL-perf2-attnres-sum-unroll`);
attn_res inner sum u8 0.832-1.084x mixed, full 0.984-0.997x res
(`METAL-perf2-attnres-inner-sum`); kept current unrolls.

## 12c3792 fresh reprofile + gate [M]

Fresh worktree `12c3792`: decode 31 tokens **68.8 tok/s / 14.48 ms GPU**, stages 15.437 ms
(attention_all 0.776 ms, attn_res 0.537 ms, attn_res_norm 0.446 ms, controller_up 0.295 ms,
pair_norm 0.239 ms, epilogue 0.214 ms); long prompt 1196 tokens **2.82 s**, final long-token
attention_all 3.745 ms (`METAL-perf2-engine-reprofile-9c5`).
Gate run (`METAL-perf2-engine-9c5-gate`): 69.2 tok/s / 14.45 ms;
`IX_CHUNK=1` vs default `ix state` for 300-token prompt byte-identical
(`STATE_CHUNK_IDENTICAL=0`); `engine/check.py` final y error 0.7282; `engine/loss.py`
1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000, KL 0.00318; 128-ID output
801 bytes matches gate prefix.

## 10fd564 micro: 8-part reduction loop unroll neutral [M]

Added `#pragma clang loop unroll(full)` to the 8-part shared reduction loops in `rms_norm`,
`pair_norm`, `attn_res_norm`: hash-equal but neutral — rms 0.993x, pair 1.006x,
res2/res3/norm 1.001-1.003x (`METAL-perf2-red8-loops`); kept original loops.

## 59a2ab1 micro: prompt attention shared local scores retested [M]

Retested `threadgroup float scoresS[1024]` for local prompt attention layers with the current
unroll8 global-split kernel: hash-out equal but neutral/slightly slower — dyn0 pos384
0.990-0.996x, pos900 0.986-0.991x, pos1100 0.966-0.999x; dyn1 unchanged ~1.0
(`METAL-perf2-prompt-attn-sharedscore2`). Kept device `mine` buffer.

## 5c1ad9a reprofile + gate + attention_all barrier split rejection [M]

Fresh worktree `5c1ad9a`: decode 31 tokens **69.7 tok/s / 14.29 ms GPU**, stages 15.262 ms
(attention_all 0.833 ms, attn_res 0.561 ms, attn_res_norm 0.478 ms, controller_up 0.294 ms,
epilogue 0.236 ms, pair_norm 0.231 ms).
Gate (`METAL-perf2-engine-b0-gate`): 69.0 tok/s / 14.48 ms; `IX_CHUNK=1` vs default `ix state`
for 300-token prompt byte-identical; `check.py` final y error 0.7282; `loss.py` 1.1171 vs ref
1.1144 nats, top-1 0.840, same top token 1.000, KL 0.00318; 128-ID output 801 bytes.
Rejected hash-out equal attention_all barrier split (local branch uses mem_threadgroup only,
global uses mem_threadgroup|mem_device): neutral/mixed 0.985-1.007x at short/pos512, one
noisy 0.701x long sample, ~0.99x in repeat (`METAL-perf2-attn-barrier-split`); kept unified
barrier.

## ccf8ede fresh reprofile + gate [M]

Fresh worktree `ccf8ede`: decode 31 tokens **68.9 tok/s / 14.47 ms GPU**, stages 15.269 ms
(attention_all 0.801 ms, attn_res 0.547 ms, attn_res_norm 0.435 ms, controller_up 0.296 ms,
pair_norm 0.238 ms, epilogue 0.200 ms); long prompt 1196 tokens **2.74 s**, final long-token
attention_all 3.696 ms. Gate: `IX_CHUNK=1` vs default state identical, `check.py` final y error
0.7282, `loss.py` 1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000, KL 0.00318.

## b2700fe micro: attention_all shared 2048-score buffer rejected [M]

Tested replacing global `scoreOut` local/global score traffic with `threadgroup float scoresS[2048]` in
`attention_all` (2048 scores limits pos-first<2048; hash mismatch on dyn path due missed write, local path
hash-equal). Timing gain tiny and inconsistent: pos57 1.011-1.013x, pos512 1.002-1.016x, pos1200
0.991-1.060x mixed (`METAL-perf2-attn-allshared`). Rejected: ~1% peak gain not worth 8KB/occupancy
or cap limit; kept current kernel.

## ad13492 reprofile + gate + attention wrap-split rejection [M]

Fresh worktree `ad13492` (includes `76eeb0d` multi-token dispatch/routing merge):
decode 31 tokens **69.6 tok/s / 14.31 ms GPU**, stages 15.387 ms
(attention_all 0.873 ms, attn_res 0.582 ms, attn_res_norm 0.480 ms, controller_up 0.298 ms,
pair_norm 0.241 ms, epilogue 0.226 ms); long prompt 1196 tokens **2.66 s**, final
attention_all 3.677 ms, stages 18.426 ms.
Gates: `IX_CHUNK=1` vs default `ix state` 300-token prompt byte-identical; `check.py` final y
error 0.7282; `loss.py` 1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000,
KL 0.00318; 128-ID output 801 bytes.
Rejected hash-out equal ring-wrap branch split in prompt `attention` and `attention_all` local
loops (split at RING wrap into two loops): prompt mixed/neutral (`METAL-perf2-attn-wrapsplit`,
`METAL-perf2-attn-pw-repeat`: 0.985-1.040x, mostly ~1.00x), decode mixed/neutral with one noisy
0.449x long sample; kept original single loops.

## 4fb53ea micro: attention_all score-loop-only unroll8 rejected [M]

Raised only the phase-2 score loops of `attention_all` to `unroll_count(8)` while keeping V
loops at 4: hash-out equal but neutral/mixed across 3 runs — pos57 1.006-1.027x, pos256
0.997-1.004x, pos512 1.001-1.004x, pos1200 local 0.963-1.008x, pos1200 global 0.996-1.000x
(`METAL-perf2-attn-score-u8`); kept score loops at 4.

## 5199c2e fresh reprofile + gate + conv_chunk explicit past scalars rejected [M]

Fresh worktree `5199c2e`: decode 31 tokens **68.5 tok/s / 14.53 ms GPU**, stages 15.448 ms
(attention_all 0.813 ms, attn_res 0.517 ms, attn_res_norm 0.453 ms, controller_up 0.298 ms,
pair_norm 0.239 ms, epilogue 0.217 ms); long prompt 1196 tokens **2.44 s**, final
attention_all **3.662 ms**, stages 18.235 ms.
Gates (`METAL-perf2-engine-reprofile-9d`): `IX_CHUNK=1` vs default 300-token state
byte-identical; 1208-token state 242,230,276 B; 128-ID output 801 bytes (69.3 tok/s gate
decode); 8-token long decode 49 B; `check.py` final y error 0.7282; `loss.py` 1.1171 vs ref
1.1144 nats, top-1 0.840, same top token 1.000, KL 0.00318.
Added `probes/metal-undoc/conv_ab.swift` (conv_static + residual harness). Rejected hash-equal
replacing `float past[4]` + loop in `conv_chunk` with explicit p1/p2/p3 scalars: conv_static
0.993-1.004x, residual 1.003-1.010x neutral across 3 runs (`METAL-perf2-conv-explicit`); kept
original loop.

## 4a2bedf micro: attention_all KV bit CSE + attn_res single-barrier tid0 softmax rejected [M]

- `attention_all` phase1 explicit shared `ushort kb/vb` reused for `kcur/vcur` and ring `K/V`
  stores (guaranteeing one clip_gain/sqrt per channel): hash-out equal across pos57/256/512/1200
  local/global, but neutral (~0.999-1.014x, 3 runs; `METAL-perf2-attn-kvcse`); compiler already
  CSEs it. Kept original code.
- `attn_res`/`attn_res_norm` single-barrier variant where tid0 computes all 24-part sums,
  rsqrt and softmax serially (removing `rS/eS` and one barrier): hash-equal but clearly slower —
  res2 0.826-0.888x, res3 0.808-0.850x, norm 0.911-0.918x (`METAL-perf2-attnres-1bar`); kept
  parallel per-source reduction + barrier.

## Folding sweep: what gained nothing [M]

Paired steps in one process at position 1,160, both orders, same bits everywhere. The same library against itself
(`FL-fold-same-1`, 256 pairs a run) gave -0.08 / -0.08 and +0.15 / +0.06 ms, so one run of one token cannot show less than about 0.15 ms.

- **FP8 by shift in the expert kernels for two to four users**: check of 8 0.12 to 0.28 ms slower (NVFP4) and 0.08 to 0.20 slower (MXFP8)
  (`FL-fold-thin-nv-8`, `FL-fold-thin-mx-8`). They keep the table. The kernels for one user and for eight or more gain.
- **1 / (1 + exp(-x)) from a fast guess and two corrections**: -0.13 to +0.04 ms per token, -0.02 to +0.08 per check of 8 (`FL-fold-sigmoid-*`).
- **Router with four neighbouring experts per lane, no arrays** (from ix-metal): -0.17 to +0.18 ms per token, mixed at 4 and 8 (`FL-fold-route-*`).
- **Threadgroups of 64 instead of 256** in controller_up: -0.08 to +0.00 ms per token. In epilogue and swiglu: -0.04 to +0.05 (`FL-fold-w-ctl64b`, `FL-fold-w-rest64`).
- **E4M3 rounding by adding a large float** (from ix-astra) is kept because it is simpler. Alone it is within the noise at one token
  (-0.01 to +0.10, `FL-fold-quant-1b`) and small at 8 and 512 (0.04 to 0.15 and 0.08 to 0.55).
