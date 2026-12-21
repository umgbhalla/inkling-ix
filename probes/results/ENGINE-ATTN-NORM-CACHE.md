# ENGINE-ATTN-NORM — attention_all loop split/wrap + rms_norm/pair_norm value caching [M]

Date: 2026-12-22. Owner: ix-metal. Files: `engine/kernels/attention.metal`
(`attention_all` only; `wo_conv` untouched), `engine/kernels/stream.metal`
(`rms_norm`, `pair_norm`; `attn_res`/`attn_res_norm` keep 690f233). Base: `origin/main`
`6b89e56`.

## 1. attention_all: split the current key out of both loops, wrap rows incrementally, unroll rel [M]

Arithmetic is bit-identical: the current token `j == a.pos` is still processed last for its
own SIMD group (`own = (a.pos - a.first) & 7`), with `biasS[0]`; all other keys stay in
increasing `j` order. Local ring rows now advance `row += 8; if (!dyn && row >= RING) row -= RING`
instead of `j % RING` (RING=1152 is 8-aligned; global rows stay absolute `j`). Rel/bias loops
get `#pragma clang loop unroll(full)`.

Isolated hash-equal ABBA (`probes/metal-undoc/attention_phase_ab.swift`, batched 20 reps in one
encoder, fresh buffers per hash, cap=max(64,pos+1)):
```
curkey vs base: pos 57 1.048x, pos 153 1.068x, pos 512 1.090x (2 runs, hash-equal)
curkey_incrow vs curkey: pos 57 1.003x, pos 153 1.025x, pos 512 1.043x
curkey_row_unrollrel vs curkey_incrow: pos 57 1.004x, pos 153 1.009x, pos 512 1.028x
```
(`METAL-perf2-attn-curkey-kernel`, `...-curkey-variants`, `...-unrollrel-kernel`).

Rejected hash-equal variants (all in `METAL-perf2-attn-*` clean runs):
- shared `scoresS[1024]` for local layers: 1.003x pos57, 0.937x pos153, 1.030x pos512;
  neutral/slower at decode lengths, adds 4KB shared.
- compute `r[16]` once in tid0 shared `rS`: 0.988x pos57, 1.004x pos153, 1.028x pos512.
- explicit 16 scalar `r` terms: 1.029x pos57, 1.005x pos153, 1.001x pos512 (neutral engine
  profile `1.039 ms` vs `1.032 ms`); not adopted over unrollrel.
- tid0 explicit r + shared `rS`: 1.004x pos57, 1.007x pos153, 0.997x pos512.
- tid0 loop r + shared `rS` (unrolled / plain): 0.983x-1.037x pos57, 0.982x-0.996x pos153,
  1.013x-1.032x pos512.
- phase probes (no output, timing only): KV+Q phase layout ~10us, rel/bias ~10us, phase2 ~20us
  at isolated clock; removing rel/bias (output changes, timing only) dropped kernel 40.9->31.1us.

Engine gate on `6b89e56`: full 26-token trace byte-identical (`TRACE_IDENTICAL=0`), 128/128
greedy IDs match. Profile stage `attention_all`: baseline 1.084ms/48x22.6us (`reprofile-latest`)
vs 1.032ms/48x21.5us with combined attention candidate (`attnrow-profile`), -0.052ms.

## 2. rms_norm / pair_norm: cache the 9 per-thread inputs in registers [M]

H=2304 and the launch is always exactly 256 threads (`by: 256`), so each thread owns 9 channels
`tid + k*256`. Both kernels previously read their input(s) twice (sum pass then write pass) in a
non-unrolled loop. Now they load once into `xv[9]` / `dv[9],mv[9]` with a full unroll, accumulate
the same per-thread sum order, then write from registers. Bit-identical output hash.

Isolated hash-equal ABBA (`probes/metal-undoc/rms_norm_ab.swift`, `pair_norm_ab.swift`,
100 batched reps, 2 runs):
```
run1: rms_norm 6.00 -> 4.45 us (1.348x), pair_norm 5.83 -> 3.33 us (1.752x)
run2: rms_norm 5.99 -> 4.47 us (1.340x), pair_norm 6.32 -> 3.79 us (1.666x)
```
(`METAL-perf2-normcache-kernel`).

Engine profile on `6b89e56`:
- baseline `METAL-perf2-engine-reprofile-latest`: rms_norm 0.402ms (54x7.5us),
  pair_norm 0.284ms (48x5.9us), attention_all 1.084ms (48x22.6us), stages 16.114ms.
- new clean profile `METAL-perf2-engine-norm-attn-profile`: rms_norm 0.300ms (54x5.5us, -25%),
  pair_norm 0.234ms (48x4.9us, -18%), attention_all 1.033ms (48x21.5us), stages 15.640ms,
  decode 31 tokens: 67.1 tok/s, 14.83 ms GPU/token (vs 65.5 tok/s/15.19ms baseline).
- prompt-260 profile second chunk + final step (`p260_base/new` in temp run): final single-token
  step rms_norm 0.469->0.366ms, pair_norm 0.364->0.267ms; 128-token chunk prompt rms_norm
  2.504->2.389ms, pair_norm 2.469->2.325ms.

Engine gates: full 26-token trace byte-identical to `6b89e56` (`METAL-perf2-engine-norm-attn-trace`),
128/128 greedy IDs match (`...-norm-attn-ab`). Paired A/B runs (`...-norm-attn-ab`, `ab2`)
were noisy because other agents were compiling/running engine checks during the window; median of
interleaved AB2 runs NEW 63.0 tok/s / 15.75ms GPU vs BASE 62.4 tok/s / 16.01ms GPU (-0.26ms),
with drift/outliers (one NEW 58.5 tok/s, one BASE 61.3). The clean profile pairs and isolated
hash-equal kernel ABBA are the authoritative stage-level evidence.

## 3. Notes
- Attention candidate on its own (`METAL-perf2-engine-attnrow-*`): trace identical, 128 IDs
  match, A/B pass1 65.3 vs 65.05 tok/s, pass2 64.0 vs 63.95 tok/s; profile attention_all
  1.032ms. Combined with norm caches above.
- `wo_conv` and `head_screen.metal` were left untouched (ix-lean/ix-astra own the current
  sum-order and head changes). Rebase on the new sum-order main and recheck the new gate IDs/trace
  once `int/sum-order` + the head fix land.

## 4. attn_res / attn_res_norm: parallel per-source reductions + cached norm values [M]

Added after 68d95bc/891bc0f, on same base 891bc0f:
- Thread 0 previously summed `part[i][n]` over `i=0..23` sequentially for each source
  `n=0..nsrc-1`. Now threads `tid < nsrc` each own one source (`for i=0..23 sum += part[i][tid]`,
  same per-source sum order), store `rS[tid]` and `eS[tid]` in shared memory; after a barrier
  thread 0 performs the same ordered `top = max(...)`, `exp(e-top)`, `z += p`, `p *= r` loop
  reading those shared values. All FP operations and their order per source/output are unchanged.
- `attn_res_norm` also caches the 9 `uS` values per tid<256 in `uv[9]` with full unroll for the
  norm write pass (same per-thread sum order; output bit-identical).

Isolated hash-equal ABBA (`probes/metal-undoc/attn_res_ab.swift`, 50 batched reps, 2 runs):
```
run1: res2 14.40 -> 13.16 us (1.095x), res3 18.59 -> 17.31 us (1.074x), norm 16.41 -> 15.20 us (1.079x)
run2: res2 13.16 -> 11.86 us (1.109x), res3 15.36 -> 13.52 us (1.136x), norm 13.28 -> 11.64 us (1.141x)
HASH res2/res3/norm true in both runs
```
(`METAL-perf2-attnres-laneuv-kernel`; uv-only vs base norm 1.048/1.167x in
`METAL-perf2-attnres-normcache-kernel`; res2/res3 neutral within noise.)

Engine gates on `891bc0f`: full 26-token trace byte-identical (`TRACE_IDENTICAL=0`), 128/128
greedy IDs match. Clean paired A/B (`METAL-perf2-engine-laneuv-ab`, BASE/NEW/NEW/BASE x2):
```
pass1 BASE 66.6 / 66.5 tok/s (15.00 / 15.04 ms GPU)  NEW 66.9 / 66.9 (14.94 / 14.96)
pass2 BASE 66.3 / 66.3 tok/s (15.08 / 15.09 ms GPU)  NEW 67.2 / 66.4 (14.88 / 15.05)
=> +0.43 tok/s average, -0.095 ms GPU/token, every pair NEW faster
```
Profile (`METAL-perf2-engine-laneuv-profile`): attn_res_norm 0.547 ms (44x12.4us),
attn_res 0.527 ms (52x10.1us), rms_norm 0.313 ms, pair_norm 0.225 ms, stages 15.866 ms,
decode 66.4 tok/s / 15.00 ms GPU.

Tried and discarded: changing Engine `threads()` threadgroup width 256 -> 64 (isolated geom probe
showed controller_up 17.4->14.7us, epilogue 8.6->8.1us hash-equal, but engine profile
controller_up 0.310->0.323ms, near-neutral and Engine.swift is ix-lean-owned; reverted).

## 5. Rebase + new sum-order/head gate verification on `f88f664` [M]

Rebased onto `origin/main` `f88f664` (merged int/sum-order + chain-live head fix; our earlier
68d95bc/891bc0f are ancestors). New gate is different from the old trace/ID gate as expected:
- Full 26-token trace **byte-identical** to baseline `f88f664` (`TRACE_IDENTICAL_VS_F88=0`,
  `METAL-perf2-engine-newgate-trace`); 128/128 greedy IDs match baseline (`IDS_MATCH_F88`).
- `engine/check.py`: final y error 0.7282 vs `vectors/t1_trace.npz`.
- `engine/loss.py` on the new trace: engine loss **1.1171** vs reference **1.1144** nats,
  top-1 0.840 both, same top token 1.000, mean KL 0.00318, GPU pick=argmax 1.000.
- Isolated hash-equal attn_res/norm lane+uv ABBA remains 1.07-1.14x
  (`METAL-perf2-attnres-laneuv-kernel`); profile baseline `f88f664` already includes 68d95bc:
  attn_res 0.548 -> 0.536 ms, attn_res_norm 0.619 -> 0.574 ms, stages 16.246 -> 15.954 ms
  (`METAL-perf2-engine-newgate-laneuv-profile/{base.out,new.out}`).
- Paired A/B on new gate (`METAL-perf2-engine-newgate-laneuv-ab`, BASE/NEW/NEW/BASE x2):
  pass1 BASE 66.4/66.3, NEW 66.0/66.5 tok/s; pass2 BASE 65.8/65.1, NEW 66.1/66.2
  (overall avg NEW 66.2 vs BASE 65.9, GPU 15.09 vs 15.17 ms; noise/drift present).
