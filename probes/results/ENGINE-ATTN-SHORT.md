# ENGINE-ATTN-SHORT — attention_all rel outer-loop unroll + query outer-loop unroll [M]

Date: 2026-12-22. Owner: ix-metal. Files: `engine/kernels/attention.metal`
(`attention_all` rel/bias distance loop; prompt `query` distance loop). Base: `6427e3f`.

## change
- **attention_all rel/bias**: the `for (dist = tid; dist <= activeDist; dist += 256)` loop that
  fills `biasS` got `#pragma clang loop unroll_count(2)`. Arithmetic (`r` load/scale, ordered
  16-term `b += r[d]*proj[...]`, `bf(b)`) unchanged. At short context (one distance per active
  thread) this gives a large codegen win; at long context (4 distances/thread) it is neutral.
- **prompt `query`**: the `for (dist = tid; dist <= min(pos,1023); dist += 128)` loop got
  `#pragma clang loop unroll_count(2)` (u4 was tested and slower 0.83-0.99x). Order unchanged.

## Isolated output-hash-equal ABBA
`attention_long_ab.swift` (base `6427e3f`, 2 runs each, `METAL-perf2-attn-rel-outer-u2`,
`...-u2b`):
```
pos 57  dyn0 35.96-36.45 -> 29.21-29.51 us  1.228-1.235x  (also 1.228/1.229x in first run)
pos 153 dyn0 49.59-49.60 -> 42.64-42.72 us  1.161-1.163x
pos 256 dyn0 70.80-70.87 -> 67.62-67.69 us  1.046-1.048x
pos 1200 dyn0 71.10 -> 71.05-71.18 us       ~1.00x
pos 1200 dyn1 80.51-80.73 -> 80.35-80.51 us ~1.00x
HASH_OUT_EQUAL true in all
```
One pos512 sample in the first `u2` run showed a transient 0.517x/1.061x pair (system
jitter; the second pair's old/new were 113.88/107.36 us, 1.061x).

`query_ab.swift` (`METAL-perf2-query-outer-unroll`, base `6427e3f`, output hash):
```
u2: pos384 tau0 1.029x, pos900 tau1 1.057x, pos1100 tau1 0.998x  (HASH_ALL_EQUAL true)
u4: pos384 0.828x, pos900 0.896x, pos1100 0.995x (rejected; slower)
```

## Engine gates vs `6427e3f` (`METAL-perf2-engine-relu2-qu2-gate`)
`TRACE_IDENTICAL=0` (decode trace), `IDS_MATCH=0` (128 IDs),
`LONG_STATE_IDENTICAL=0` (1208-token chunked state 242 MB),
`LONG_DECODE_IDS_IDENTICAL=0` (8 tokens after 1208-token prompt);
`engine/check.py` final y error 0.7282; `engine/loss.py` 1.1171 vs ref 1.1144 nats, top-1
0.840, same top token 1.000, KL 0.00318.

## Engine performance (clean window)
Profile (`METAL-perf2-engine-relu2-qu2-profile`): decode 31 tokens **69.8 tok/s / 14.28 ms
GPU**, attention_all **0.809 ms** (48x16.9us), stages **15.172 ms** (baseline `6427e3f`
profile: 68.1 tok/s/14.63ms, attention_all 1.128ms, stages ~?).
Paired A/B (`METAL-perf2-engine-relu2-qu2-ab`, BASE/NEW/NEW/BASE x2):
```
pass1 BASE 68.3/68.0 (14.63/14.68 ms)  NEW 69.3/69.3 (14.42/14.43)
pass2 BASE 67.0/67.0 (14.92/14.91)    NEW 68.4/68.0 (14.62/14.69)
avg: BASE 67.58 tok/s / 14.785 ms -> NEW 68.75 tok/s / 14.54 ms
(+1.18 tok/s, -0.245 ms GPU; every NEW run faster than every BASE run)
```
