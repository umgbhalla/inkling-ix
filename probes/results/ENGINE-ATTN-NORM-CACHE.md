# ENGINE-ATTN-NORM — attention_all loop split/wrap + rms_norm/pair_norm value caching [M]

Date: 2026-12-22. Owner: ix-metal. Files: `engine/kernels/attention.metal`
(`attention_all` only; `wo_conv` untouched), `engine/kernels/stream.metal`
(`rms_norm`, `pair_norm`; `attn_res`/`attn_res_norm` keep 943dbd0). Base: `origin/main`
`7a0d6a3`.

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

Engine gate on `7a0d6a3`: full 26-token trace byte-identical (`TRACE_IDENTICAL=0`), 128/128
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

Engine profile on `7a0d6a3`:
- baseline `METAL-perf2-engine-reprofile-latest`: rms_norm 0.402ms (54x7.5us),
  pair_norm 0.284ms (48x5.9us), attention_all 1.084ms (48x22.6us), stages 16.114ms.
- new clean profile `METAL-perf2-engine-norm-attn-profile`: rms_norm 0.300ms (54x5.5us, -25%),
  pair_norm 0.234ms (48x4.9us, -18%), attention_all 1.033ms (48x21.5us), stages 15.640ms,
  decode 31 tokens: 67.1 tok/s, 14.83 ms GPU/token (vs 65.5 tok/s/15.19ms baseline).
- prompt-260 profile second chunk + final step (`p260_base/new` in temp run): final single-token
  step rms_norm 0.469->0.366ms, pair_norm 0.364->0.267ms; 128-token chunk prompt rms_norm
  2.504->2.389ms, pair_norm 2.469->2.325ms.

Engine gates: full 26-token trace byte-identical to `7a0d6a3` (`METAL-perf2-engine-norm-attn-trace`),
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

Added after 7b09d9b/d113e19, on same base d113e19:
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

Engine gates on `d113e19`: full 26-token trace byte-identical (`TRACE_IDENTICAL=0`), 128/128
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

## 5. Rebase + new sum-order/head gate verification on `bd8732a` [M]

Rebased onto `origin/main` `bd8732a` (merged int/sum-order + chain-live head fix; our earlier
7b09d9b/d113e19 are ancestors). New gate is different from the old trace/ID gate as expected:
- Full 26-token trace **byte-identical** to baseline `bd8732a` (`TRACE_IDENTICAL_VS_F88=0`,
  `METAL-perf2-engine-newgate-trace`); 128/128 greedy IDs match baseline (`IDS_MATCH_F88`).
- `engine/check.py`: final y error 0.7282 vs `vectors/t1_trace.npz`.
- `engine/loss.py` on the new trace: engine loss **1.1171** vs reference **1.1144** nats,
  top-1 0.840 both, same top token 1.000, mean KL 0.00318, GPU pick=argmax 1.000.
- Isolated hash-equal attn_res/norm lane+uv ABBA remains 1.07-1.14x
  (`METAL-perf2-attnres-laneuv-kernel`); profile baseline `bd8732a` already includes 7b09d9b:
  attn_res 0.548 -> 0.536 ms, attn_res_norm 0.619 -> 0.574 ms, stages 16.246 -> 15.954 ms
  (`METAL-perf2-engine-newgate-laneuv-profile/{base.out,new.out}`).
- Paired A/B on new gate (`METAL-perf2-engine-newgate-laneuv-ab`, BASE/NEW/NEW/BASE x2):
  pass1 BASE 66.4/66.3, NEW 66.0/66.5 tok/s; pass2 BASE 65.8/65.1, NEW 66.1/66.2
  (overall avg NEW 66.2 vs BASE 65.9, GPU 15.09 vs 15.17 ms; noise/drift present).

## 6. Stream kernel weight caching + controller_up vector loads (d2468d5) [M]

- **`rms_norm`**: caches both the 9 inputs `xv[9]` and the 9 f32-widened weights `wv[9]`
  during the sum pass, so the write pass issues no weight loads. Hash-equal isolated ABBA:
  1.536x and 1.506x in dedicated runs (`METAL-perf2-rms-wvcache`), 1.393-1.706x in combo
  runs (`METAL-perf2-stream-combo-kernels`). Engine profile: `rms_norm` 0.306 ms (54x5.7us)
  -> **0.182 ms (54x3.4us, -40%)**.
- **`attn_res_norm`**: caches `wv[9]` (widened norm weights) in the `uS` sum pass and uses it
  in the write pass; also `#pragma clang loop unroll(full)` on the inner 24-part source sum.
  Hash-equal isolated: 1.388x/1.382x norm in dedicated run (`METAL-perf2-attnres-wvcache`,
  res2/res3 unchanged 0.987-1.114x), norm-only unroll 1.019/1.068x
  (`METAL-perf2-attnres-normU24`), combo 1.122-1.136x with res2/res3 ~1.0
  (`METAL-perf2-stream-combo-kernels`). Engine profile: `attn_res_norm` 0.519 ms (44x11.8us)
  -> **0.427 ms (44x9.7us, -18%)**.
- **`controller_up`**: loads `gain`/`forget` as aligned `ushort4` (controller tensors are
  16-byte aligned in the official checkpoint; verified all gain/forget offsets mod 16 = 0)
  and `h` as `float4`, keeping per-output addition order i=0..63. Hash-equal isolated:
  1.051x/1.066x and 1.018-1.038x in combo runs (`METAL-perf2-controller-vec-kernel`).
  Engine profile controller_up 0.325 -> 0.342 ms is within noise; kept for the consistent
  isolated win.
- **Rejected query kernel variants**: unroll-full + tau branch split (`queryU`): 0.935x pos384,
  0.987x pos900, 1.059x pos1100; explicit scalar r0..r15 (`queryE`): 1.010x, 0.971x, 0.994x
  (`METAL-perf2-query-variants`, all hash-equal inputs/outputs); not adopted.

Engine gates vs `d2468d5` (`METAL-perf2-engine-streamcombo-gate`): full decode trace
`TRACE_IDENTICAL=0`, 128 IDs `IDS_MATCH=0`, `engine/check.py` final y error 0.7282,
`engine/loss.py` 1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000, KL 0.00318.
Clean profile (`METAL-perf2-engine-streamcombo-profile`): rms_norm 0.182 ms, attn_res_norm
0.427 ms, attn_res 0.511 ms, pair_norm 0.234 ms, stages 15.605 ms, decode 67.5 tok/s /
14.74 ms GPU/token. Paired A/B (`METAL-perf2-engine-streamcombo-ab`, BASE/NEW/NEW/BASE x3)
was noisy/drifting: overall avg NEW 63.63 vs BASE 63.35 tok/s, GPU 15.71 vs 15.78 ms; the
profile stage reductions (-0.216 ms on rms+attn_res_norm) and hash-equal isolated ABBA are
the primary evidence.

## 7. Rebase onto `9fa0eae` (parallel dense chains) [M]
Rebased cleanly; verified against baseline `9fa0eae` (`METAL-perf2-engine-newgate4-streamcombo`):
`TRACE_IDENTICAL=0`, `IDS_MATCH=0`; `engine/check.py` final y error 0.7282; `engine/loss.py`
1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000, KL 0.00318.
In the same clean run: BASE 67.0 tok/s / 14.93 ms GPU vs NEW **68.1 tok/s / 14.66 ms**
(-0.27 ms, +1.1 tok/s).

## 8. Raise attn_res/attn_res_norm nsrc/output loop unroll from 2 to 4 [M]

Changed the six `unroll_count(2)` pragmas in `attn_res`/`attn_res_norm` (nsrc source loops in
each kernel + output accumulation loops in attn_res) to `unroll_count(4)`. Hash-equal isolated
ABBA vs `b0b4466` (`METAL-perf2-attnres-u4`, 2 runs):
```
res2 1.024x / 1.020x, res3 1.011x / 1.012x, norm 1.023x / 1.022x
HASH res2/res3/norm true in both runs
```
Engine gates vs `b0b4466` (`METAL-perf2-engine-attnres-u4-gate`): `TRACE_IDENTICAL=0`,
`IDS_MATCH=0`, `LONG_STATE_IDENTICAL=0` (1208-token state 242 MB),
`LONG_DECODE_IDS_IDENTICAL=0`; `engine/check.py` final y error 0.7282; `engine/loss.py`
1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000, KL 0.00318.
Latest clean profile at `b0b4466` (`METAL-perf2-engine-reprofile-079`): 68.5 tok/s /
14.53 ms GPU, attention_all 1.022 ms, attn_res 0.587 ms, attn_res_norm 0.470 ms,
controller_up 0.364 ms, epilogue 0.235 ms.

## 9. controller_up vector load loop: unroll_count(8) instead of full unroll [M]

With the ushort4/float4 load loop, full unrolling 16 iterations caused extra register
pressure; `#pragma clang loop unroll_count(8)` is faster. Hash-equal isolated ABBA vs
`7f93e7c` (`METAL-perf2-controller-loader-unroll`):
```
unroll_count(4): 1.082x
unroll_count(8): 1.128x (old 5.41 -> new 4.80 us)
HASH_EQUAL true for both
```
Engine profile (`METAL-perf2-engine-ctrlu8-profile`): `controller_up` **0.350 -> 0.295 ms**
(48x7.3 -> 48x6.1us, -16%), decode 68.7 tok/s / 14.50 ms, stages 15.327 ms.
Gates vs `7f93e7c` (`METAL-perf2-engine-ctrlu8-gate`): `TRACE_IDENTICAL=0`, `IDS_MATCH=0`,
`LONG_STATE_IDENTICAL=0` (1208-token state), `LONG_DECODE_IDS_IDENTICAL=0`;
`engine/check.py` final y error 0.7282; `engine/loss.py` 1.1171 vs ref 1.1144 nats, top-1
0.840, same top token 1.000, KL 0.00318.

## 10. attn_res / attn_res_norm: explicit scalar x0..x4 registers instead of dynamic `x[5]` [M]

Replaced the runtime-indexed `float3 x[5]` arrays in `attn_res` and `attn_res_norm` with explicit
`float3 x0..x4` registers and five compile-time-guarded source loads/accumulations (`N < a.nsrc`),
preserving exact per-source order, arithmetic, and shared `part[24][...]`/`pS`/`rS`/`eS` layout.
Removes dynamic local-array indexing/spill around the nsrc loops. Hash-equal isolated ABBA
(`probes/metal-undoc/attn_res_ab.swift`, baseline `4fb53ea`):
```
run1: res2 11.51->9.88us 1.166x, res3 15.88->12.87us 1.233x, norm 10.22->8.62us 1.186x
run2: res2 12.71->9.95us 1.278x, res3 16.96->13.96us 1.215x, norm 10.42->8.98us 1.160x
run3: res2 1.047x, res3 1.242x, norm 1.174x
HASH res2/res3/norm true all runs
```
Engine profile (clean `METAL-perf2-engine-rsx-profile-gate`, same window baseline `ad13492`):
`attn_res` 0.582->0.498 ms (52x11.2->9.6 us), `attn_res_norm` 0.480->0.429 ms
(44x10.9->9.8 us), stages 15.387->15.258 ms. Long-prompt profile run was concurrent-load
throttled (3.85 s vs 2.66 s baseline; `attn_res` 0.787 vs 0.561 ms), so isolated ABBA is authoritative.
Gates (`METAL-perf2-engine-rsx-profile-gate`): `IX_CHUNK=1` vs default 300-token `ix state`
byte-identical; 1208-token state 242,230,276 B; `engine/check.py` final y error 0.7282;
`engine/loss.py` engine 1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000,
KL 0.00318; 128-ID output 801 bytes; 8-token long decode 49 B generated.

## 11. attn_res / attn_res_norm: explicit scalar softmax registers in tid0 [M]

Replaced the runtime-indexed `e[5]` arrays and `n < a.nsrc` softmax loops in the tid0 block of
`attn_res` (many/two/one) and `attn_res_norm` with explicit `e0..e4` registers and five
compile-time-guarded max/exp/pS writes, preserving ascending-source order, max order, z sum
order, `p *= rS[N]` and pS layout. Hash-equal isolated ABBA vs `8d0eb1d` (`attn_res_ab.swift`):
```
run1: res2 10.30->9.95us 1.035x, res3 14.17->13.26us 1.068x, norm 9.39->9.01us 1.042x
run2: res2 1.022x, res3 1.192x, norm 1.020x
run3: res2 1.033x, res3 0.965x, norm 1.029x
HASH res2/res3/norm true all runs
```
Fresh baseline profile (`METAL-perf2-engine-reprofile-c3`, 8d0eb1d after d9b36ad):
decode 31 tokens 69.9 tok/s/14.25 ms GPU, stages 15.358 ms (attention_all 0.855,
attn_res 0.545, attn_res_norm 0.447, controller_up 0.293, epilogue 0.251, pair_norm 0.233);
long prompt 1196 tokens 2.44 s, final attention_all 3.700 ms, stages 18.174 ms.
New profile/profile-gate (`METAL-perf2-engine-smx-profile-gate`): decode 68.9 tok/s/14.45 ms,
attn_res 0.515 ms, attn_res_norm 0.442 ms; long prompt 2.46 s attention_all 3.693 ms.
Gates: `IX_CHUNK=1` vs default 300-token `ix state` byte-identical; 1208-token state
242,230,276 B; `check.py` final y error 0.7282; `loss.py` 1.1171 vs ref 1.1144 nats, top-1
0.840, same top token 1.000, KL 0.00318; 128-ID output 801 bytes; 8-token long decode 49 B.
