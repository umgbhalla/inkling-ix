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
