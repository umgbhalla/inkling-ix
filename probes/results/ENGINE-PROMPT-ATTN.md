# ENGINE-PROMPT-ATTN — hoist dynamic/local branch in prompt `attention` kernel [M]

Date: 2026-12-22. Owner: ix-metal. File: `engine/kernels/attention.metal`, kernel
`attention` only (single-token decode uses `attention_all`, unchanged). Base: `origin/main`
`abd92f3` (new sum-order/head gate + attn_res lane+uv).

## Change
For prompt chunks (`Engine.attentionChunk`, active.count > 1), each token's `attention`
kernel evaluated `(a.dynamic ? j : j % RING)` inside every score and V iteration. Now the
uniform `a.dynamic` test is hoisted outside both loops:
- local layers (`!dyn`): seed `row = (first + sg) % RING`, advance `row += 8; if (row >= RING)
  row -= RING` (RING = 1280 is 8-aligned) instead of integer modulo each key;
- global layers (`dyn`): use absolute `j` rows with no modulo/branch.
Score/V order, `bias` distance guard, top/z/acc accumulation order, and output writes are
unchanged; only the two score loops are duplicated.

## Isolated hash-equal ABBA (`attention_prompt_ab.swift`, output hash, 20 reps/enc)
```
`METAL-perf2-prompt-attn-hoist` (2 runs):
run1: pos384 dyn0 41.94->39.90 us (1.051x), pos900 dyn0 87.00->82.59 (1.054x),
      pos1100 dyn1 105.04->98.83 (1.063x)
run2: pos384 dyn0 62.28->57.71 us (1.079x), pos900 dyn0 102.49->98.37 (1.042x),
      pos1100 dyn1 105.42->99.66 (1.058x)
HASH_OUT_EQUAL true for all six.
```
Combined prompt+decode hoist variant (`METAL-perf2-attn-hoist-all`) had identical prompt
results (1.030/1.048/1.072x) but the decode `attention_all` hoist was neutral/slightly slower
(0.987x pos57, 0.984x pos153, 1.008x pos512 hash-equal), so only the prompt `attention` hoist
was kept.

## Engine gates on `abd92f3`
- Long 1208-token chunked prompt `ix state` output **byte-identical** to baseline for short
  (300 tokens) and long (1208 tokens, crosses ring wrap and global >1024 positions):
  `STATE_IDENTICAL_DEFAULT_CHUNK=0` (`METAL-perf2-engine-promptattn-state`),
  `LONG_STATE_IDENTICAL=0` (`METAL-perf2-engine-promptattn-longstate` for shared variant,
  `METAL-perf2-engine-promptattn-hoist-state` for final hoist).
- Full 26-token decode trace byte-identical: `TRACE_IDENTICAL=0`
  (`METAL-perf2-engine-promptattn-hoist-state`).
- Prompt wall/profile measurements are heavily affected by GPU contention/thermal drift
  (`prompt 1196 tokens` observed 3.15-5.39 s between runs; reverse-order profile pair
  `METAL-perf2-engine-promptattn-hoist-profile-rev` had NEW first 4.55 s vs BASE second 5.39 s).
  The isolated hash-equal kernel ABBA and byte-identical long-prompt state are the evidence.

## Rejected variants
- **Shared local score buffer** (`threadgroup float scoresS[1024]` for `!dyn`, scoreOut for
  dyn): isolated hash-out equal 1.099x pos384, 1.058x pos900, 1.063x pos1100
  (`METAL-perf2-prompt-attn-variants`), but in engine prompt chunks (256 tokens * 24 groups =
  6144 threadgroups per layer) the extra 4 KB/threadgroup hurt profile attention stage
  77.96 ms vs 53.57 ms base and prompt 4.64 vs 3.87 s; reverted (occupancy/resource loss).
- **Row-wrap only**: isolated hash-out equal +3-4% (`METAL-perf2-prompt-attn-variants`),
  superseded by branch hoist (5-7%) with no extra resources; row-only prompt ABBA was noisy
  (`METAL-perf2-prompt-row-ab`, 2.49 vs 2.59 s average).
- **`attention_all` hoist**: hash-equal but 0.984-1.008x decode, reverted (see above).

## Rebase onto `5ef6174` (drafting + kv-live/chain-live merges) [M]
Rebased cleanly; verified against baseline `5ef6174`:
- `TRACE_IDENTICAL_VS_3B7=0`, 128/128 IDs match (`IDS_MATCH_3B7`), long 1208-token chunk
  `ix state` byte-identical (`LONG_STATE_IDENTICAL=0`, `METAL-perf2-engine-newgate2-trace`).
- `engine/check.py` final y error 0.7282; `engine/loss.py` engine 1.1171 vs ref 1.1144 nats,
  top-1 0.840, same top token 1.000, KL 0.00318.
- Decode unchanged as expected (kernel only runs for active.count > 1): 66.4 vs 66.6 tok/s
  baseline/new in the same clean run.

## 3. Drop the redundant distance guard in local layers (`e5231f6` follow-up) [M]

For local layers (`a.dynamic == 0`), `Engine` always sets `first = max(0, pos + 1 - KVLayout.window)`,
so every key in the loop has `dist = pos - j <= pos - first <= 1023`; `bias[head*1024 + dist]`
is always in range and was always added. Removed the `if (dist < 1024)` check from the local
branch of the score loop only (global branch keeps the guard). Arithmetic is unchanged; the
always-true branch removal lets the compiler optimize the local loop much better.

Output-hash-equal isolated ABBA (`attention_prompt_ab.swift`, 2 runs,
`METAL-perf2-attn-prompt-nodist-only`):
```
run1: pos384 dyn0 36.77->30.77 us (1.195x), pos900 dyn0 82.69->69.01 us (1.198x),
      pos1100 dyn0 93.87->77.97 us (1.204x), pos1100 dyn1 67.58->67.09 us (1.007x)
run2: pos384 dyn0 40.42->33.60 us (1.203x), pos900 dyn0 82.38->69.03 us (1.193x),
      pos1100 dyn0 94.20->77.91 us (1.209x), pos1100 dyn1 76.68->75.62 us (1.014x)
HASH_OUT_EQUAL true in all eight.
```
Since ~40 of 48 layer visits are local, this is ~16% on prompt attention for local layers
(remaining global layers only +1%).

Engine gates on `e5231f6` (`METAL-perf2-engine-promptattn-nodist-gate`):
- `TRACE_IDENTICAL=0` (decode trace, chunk1 `attention_all` unchanged)
- `LONG_STATE_IDENTICAL=0` for 1208-token chunked prompt state (242 MB; includes ring wrap and
  positions >1024)
- decode 128 IDs match (`IDS_MATCH=0`); 8-token decode after 1208-token prompt identical
  (`LONG_DECODE_IDS_IDENTICAL=0`, exercises local `attention_all` with `first > 0` and global
  `dyn=1` at pos>1024).

Also tested and rejected:
- `attn_res`/`attn_res_norm` warp-`simd_shuffle` source broadcast (instead of shared `rS/eS`):
  hash-equal but res2 0.914-0.980x, norm 0.943-0.958x (`METAL-perf2-attnres-shuf-kernel`);
  kept laneuv.
- `attention_all` local/global hoist + dropped local distance guard: hash-equal isolated
  1.019-1.037x pos57, 1.069-1.086x pos153, 1.078-1.087x pos512, long state + long decode IDs
  identical, but engine A/B on 128 tokens was neutral (3 ABBA passes: BASE avg 65.8 vs NEW 65.7
  tok/s; profile attention_all 1.057 vs 1.084 ms noisy) — not adopted; kept `attention_all`
  unchanged.

## 4. Split the global prompt-attention score loop at dist=1024 [M]

Prompt `attention` global layers (`dyn=1`) loop over all keys `j = first+sg .. pos` and
previously evaluated `if (dist < 1024) s += bias[head*1024+dist]` per key. Split the score
loop into:
```
for (; j + 1024 <= a.pos; j += 8)   // no bias (dist >= 1024)
for (; j <= a.pos; j += 8)          // bias[head*1024 + (a.pos - j)]
```
preserving increasing-j order per SIMD group, scoreOut writes, top, and the V/softmax loop.
Local branch unchanged from section 3.

Output-hash-equal isolated ABBA (`attention_prompt_ab.swift`, 2 runs,
`METAL-perf2-prompt-attn-globalsplit`):
```
run1: pos384 dyn0 0.996x, pos1100 dyn0 0.991x,
      pos900 dyn1 84.96->67.95 us (1.250x), pos1100 dyn1 116.10->94.80 us (1.225x),
      pos1200 dyn1 66.36->54.93 us (1.208x)
run2: pos384 dyn0 1.042x, pos1100 dyn0 0.992x,
      pos900 dyn1 83.38->67.92 us (1.227x), pos1100 dyn1 109.52->92.18 us (1.188x),
      pos1200 dyn1 113.41->90.22 us (1.257x)
HASH_OUT_EQUAL true for all ten
```
Local layers unchanged as expected; global layers (4 of 24 layers) gain ~1.19-1.26x at long
context, combining with the 1.19-1.21x local guard removal for prompt attention.

Engine gates vs `ae02cba` (`METAL-perf2-engine-promptglobalsplit-gate`):
`TRACE_IDENTICAL=0` (decode trace), `IDS_MATCH=0`, `LONG_STATE_IDENTICAL=0` for 1208-token
chunked prompt state (242 MB, exercises global layers >1024 and local ring wrap),
`LONG_DECODE_IDS_IDENTICAL=0` (8 tokens after 1208-token prompt). `engine/check.py` final y
error 0.7282; `engine/loss.py` 1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000,
KL 0.00318.

## 5. `unroll_count(2)` on prompt `attention` phase-2 loops [M]

Added `#pragma clang loop unroll_count(2)` to all five phase-2 loops of the prompt `attention`
kernel (local score, global score prefix/suffix, local V, global V), matching the decode
`attention_all` unroll change. Order/arithmetic unchanged; output hash-equal.

Output-hash-equal isolated ABBA (`attention_prompt_ab.swift`, base `07e20ec`, 2 runs,
`METAL-perf2-prompt-attn-unroll2`):
```
run1: pos384 dyn0 34.29->29.73 us (1.154x), pos1100 dyn0 72.37->55.99 us (1.292x),
      pos900 dyn1 67.39->57.41 us (1.174x), pos1100 dyn1 91.34->78.20 us (1.168x),
      pos1200 dyn1 77.17->64.92 us (1.189x)
run2: pos384 dyn0 34.35->29.58 us (1.161x), pos1100 dyn0 77.66->65.08 us (1.193x),
      pos900 dyn1 68.11->61.88 us (1.101x), pos1100 dyn1 63.32->53.40 us (1.186x),
      pos1200 dyn1 54.73->46.05 us (1.189x)
HASH_OUT_EQUAL true for all ten
```
This stacks with the local guard removal (~1.19-1.21x) and global loop split (~1.19-1.26x).

Engine gates vs `07e20ec` (`METAL-perf2-engine-prompt-u2-gate`):
`TRACE_IDENTICAL=0` (decode trace unchanged), `IDS_MATCH=0`, `LONG_STATE_IDENTICAL=0`
(1208-token chunked state 242 MB), `LONG_DECODE_IDS_IDENTICAL=0`; `engine/check.py` final y
error 0.7282; `engine/loss.py` 1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000,
KL 0.00318. Sequential prompt profile pair was invalidated by heavy clock drift (all stages,
including unchanged attention_all, slowed ~20% in the second run); the isolated hash-equal
ABBA and byte-identical long state are the evidence.

## 6. Prompt attention unroll_count(8), attention_all kept at 4 [M]

Raised only the prompt `attention` phase-2 loops to `#pragma clang loop unroll_count(8)`
while keeping decode `attention_all` at unroll 4 (full-attention unroll8 had regressed short
decode 0.960-0.969x). Output-hash-equal isolated ABBA vs `02ee825`
(`METAL-perf2-prompt-attn-u8-mix`, 2 runs):
```
pos384 dyn0 1.027x / 1.045x, pos1100 dyn0 1.022x / 1.034x,
pos900 dyn1 1.097x / 1.047x, pos1200 dyn1 1.066x / 0.996x
HASH_OUT_EQUAL true in all eight
```
`attention_all` phase-1 KV 4-tap loop hoist+full unroll was hash-equal but neutral
(0.999-1.010x, `METAL-perf2-attn-phase1-hoist`); rejected.

## 7. attn_res / attn_res_norm source/output loop unroll_count(2) [M]

Added `#pragma clang loop unroll_count(2)` to the `nsrc` source loops and output accumulation
loops in `attn_res` and `attn_res_norm` (the 24-part sum already unroll-full). Hash-equal
isolated ABBA vs `02ee825` (`METAL-perf2-attnres-loops-u2`, 2 runs):
```
res2 1.021x / 1.117x, res3 1.005x / 1.027x, norm 1.022x / 1.039x
HASH res2/res3/norm true in both runs
```

Combined engine gates vs `02ee825` (`METAL-perf2-engine-promptu8-attnresu2-gate`):
`TRACE_IDENTICAL=0`, `IDS_MATCH=0`, `LONG_STATE_IDENTICAL=0` (1208-token state),
`LONG_DECODE_IDS_IDENTICAL=0`, `engine/check.py` final y error 0.7282, `engine/loss.py`
1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000, KL 0.00318.
Clean profile at `02ee825` (`METAL-perf2-engine-reprofile-771`): 67.9 tok/s / 14.65 ms GPU,
attention_all 1.006 ms (48x21.0us), attn_res 0.508 ms, attn_res_norm 0.410 ms. Paired A/B
runs after that hit heavy system throttling (~38-45 tok/s, and `METAL-perf2-engine-u4-short-ab`
did too); isolated hash-equal ABBA + full gates are the evidence.

## 8. Rebase onto `90fa5e2` (DFlash2 drafter merge) [M]
Rebased cleanly; re-verified against baseline `90fa5e2`
(`METAL-perf2-engine-newgate5-promptu8`): `TRACE_IDENTICAL=0`, `IDS_MATCH=0`,
`LONG_STATE_IDENTICAL=0` (1208-token state), `LONG_DECODE_IDS_IDENTICAL=0`;
`engine/check.py` final y error 0.7282; `engine/loss.py` 1.1171 vs ref 1.1144 nats, top-1
0.840, same top token 1.000, KL 0.00318. (The paired decode timing in that probe was
invalidated by a sudden ~2x system throttling during the NEW run; gates are the evidence.)

## 9. `kv_store` prompt kernel: hoist dynamic branch + unroll 4-tap loop [M]

`kv_store` (prompt chunk path, 8*n groups x128) had per-tap `a.dynamic` ternaries in the
4-tap conv loop. Split local/global loops, hoisted `a.dynamic`, and added
`#pragma clang loop unroll(full)`. Per-tap tap order, source selection (`now`, chunk input,
or history ring by `((pos-lag)%PAST)*H+c`), weights, division, bf rounding and simd
reduction are unchanged.

Output-hash-equal isolated ABBA (`kv_store_ab.swift`, K/V hash, base `5b780e1`, 2 runs,
`METAL-perf2-kvstore-hoist`):
```
run1: dyn0 19.15->18.12 us (1.057x), dyn1 23.33->21.13 us (1.104x)
run2: dyn0 21.33->20.51 us (1.040x), dyn1 26.15->24.20 us (1.081x)
HASH_KV_EQUAL true for all four
```
Engine gates vs `5b780e1` (`METAL-perf2-engine-kvhoist-gate`): `TRACE_IDENTICAL=0`,
`IDS_MATCH=0`, `LONG_STATE_IDENTICAL=0` (1208-token state 242 MB, exercises local and global
chunk kv_store across ring wrap / >1024), `LONG_DECODE_IDS_IDENTICAL=0`; `engine/check.py`
final y error 0.7282; `engine/loss.py` 1.1171 vs ref 1.1144 nats, top-1 0.840, same top token
1.000, KL 0.00318. Latest profile at `5b780e1` (`METAL-perf2-engine-reprofile-715`):
67.5 tok/s / 14.74 ms GPU, attention_all 1.004 ms.

## 12. `attention_chunk`: fuse 3 query heads sharing one KV head per threadgroup [M]

Prompt chunk `attention_chunk` (24*n threadgroups, 256 threads) now maps only groups 0..7 of each
24-group token slot to work (head>=8 return immediately) and computes the three query heads
`3*kv, 3*kv+1, 3*kv+2` sharing one KV head in one threadgroup: each K/V `ushort4` load and
`widen` is reused across the 3 dot products / 3 V accumulations, with `tops/zs/accs` arrays
sized [3]. Exact per-head arithmetic, score/V order, biases, softmax, final reduction and output
writes are unchanged. New harness `probes/metal-undoc/attention_chunk_ab.swift`.
Isolated hash-equal ABBA (`METAL-perf2-attn-chunk3`, n=8 tokens, 2 runs, output AND score hashes):
```
local  pos900 win1024: 119.37->116.36 us 1.026x / 119.86->116.63 1.028x
global pos1200 win0 : 151.61->148.40 us 1.022x / 151.27->148.30 1.020x
short  pos300 win1024: 48.61->46.18 us 1.053x / 47.35->46.82 1.011x
```
Engine prompt chunk profile (`METAL-perf2-engine-chunk3-profile-gate`, baseline a428
`METAL-perf2-engine-reprofile-a428`): `attention_chunk` **37.463 -> 31.156 ms** (48x780.5 ->
649.1 us, -16.8%), prompt chunk stages 448.775 -> 442.825 ms; long prompt 1196 tokens
**2.45 -> 2.39 s**. Decode 68.7 tok/s/14.50 ms short; final attention_all 3.687 ms.
Gates vs baseline binary (`488479c`): `STATE_CHUNK_IDENTICAL=0`, `LONG_STATE_IDENTICAL=0`
(1208-token state 242,230,276 B), `LONG_IDS_IDENTICAL=0` (8-token long decode 49 B),
128-ID output 801 bytes; `check.py` final y error 0.7282; `loss.py` 1.1171 vs ref 1.1144
nats, top-1 0.840, same top token 1.000, KL 0.00318.
Also rejected prompt `attend_head` unroll counts: u6 0.965-0.993x, u10 0.910-0.987x,
u12 0.975-0.997x slower vs u8 (`METAL-perf2-attn-prompt-u6-u10-u12`); kept u8.

## 13. Fused `attention_chunk` unroll_count(6) instead of 8 [M]

Raised/lowered the five phase-2 loop pragmas in the 3-head fused prompt `attention_chunk` from
unroll_count(8) to unroll_count(6). Hash-out and hash-score equal in all runs; isolated
(`METAL-perf2-attn-chunk3-u4-u6`, 2 runs, n=8):
```
u6: local 1.009x/1.009x, global 1.010x/1.013x, short 1.011x/1.012x (all 6 positive)
u4: mixed 0.968-1.022x (rejected)
```
Engine profile (`METAL-perf2-engine-chunk3-u6-profile-gate`): `attention_chunk`
31.156 -> **30.873 ms** (48x643.2 us), prompt stages 442.825 -> **442.004 ms**; decode
**70.1 tok/s / 14.22 ms GPU** (short; 69.0 tok/s gate run); final attention_all 3.739 ms.
Gates vs baseline `a9d2f14` binary: `STATE_CHUNK_IDENTICAL=0`, `LONG_STATE_IDENTICAL=0`
(1208-token state 242,230,276 B), `LONG_IDS_IDENTICAL=0` (49 B), 128-ID 801 B; `check.py`
0.7282; `loss.py` 1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000, KL 0.00318.
