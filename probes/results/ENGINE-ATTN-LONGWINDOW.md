# ENGINE-ATTN-LONGWINDOW — local shared scores + split global score loop in attention_all [M]

Date: 2026-12-22. Owner: ix-metal. File: `engine/kernels/attention.metal` (`attention_all`
only; prompt attention/`wo_conv` untouched). Base: `origin/main` `e1c7709`.

## Motivation
ix-lean measured long-context decode falling from ~66 tok/s to ~40 at 1200 tokens, with
`attention_all` 6.4 ms of 21.6 ms there (vs ~1 ms at short context). At pos ~1200 the local
window is 1024 keys and global layers attend to ~1200 keys, so per-key loop overhead dominates.

## Change
Both branches preserve exact key order, dot order, top/max, exp, z and acc accumulation:
- **Local (`!dyn`)**: `first = max(0, pos+1-1024)` guarantees every `dist = pos-j <= 1023`, so
  the per-key `if (dist < 1024)` guard is dropped; rows wrap incrementally
  (`row += 8; if (row >= RING) row -= RING`, RING=1280 8-aligned). Scores for the local
  threadgroup now live in `threadgroup float scoresS[1024]` instead of device `scoreOut`
  (`scoreOut` is scratch, not part of trace/state). Both score and V loops are split for
  local vs global uniform branch.
- **Global (`dyn`)**: rows stay absolute `j`; the score loop is split at `j + 1024 <= pos`
  into a no-bias prefix loop and a `biasS[pos-j]` suffix loop, removing the per-key
  `if (dist < 1024)` branch while preserving increasing-j order. Current token
  (`sg == own`) is still handled last using `kcur/vcur` and writes/reads `scoresS` for local or
  `scoreOut` for global.

## Isolated output-hash-equal ABBA (`attention_long_ab.swift`, deterministic buffer reset)
`METAL-perf2-attn-long-splitglobal` (base e1c vs final):
```
pos 57 dyn0   41.16/42.33 us 1.028x
pos 512 dyn0 137.91/155.58 us 1.128x
pos 1200 dyn0 88.58/101.19 us 1.142x  (first=177 window)
pos 1100 dyn1 99.04/110.83 us 1.119x  (first=0 full history)
pos 1200 dyn1 72.11/79.30 us 1.100x
HASH_OUT_EQUAL true for all five
```
Supporting runs: local shared+hoist without split (`METAL-perf2-attn-long-variants`,
`...variants2`): local pos1200 1.095-1.146x, global 1.02x; plain hoist+no-guard local
pos1200 1.089x. Shared local scores add 4 KB/threadgroup; attention_all launches only 24
groups on a 40-core GPU so occupancy is unaffected here (unlike the rejected 6144-group prompt
chunk shared-score variant).

## Engine gates on `e1c7709` (`METAL-perf2-engine-attn-longsplit-gate`)
- Decode full 26-token trace byte-identical: `TRACE_IDENTICAL=0`
- 128/128 decode IDs match: `IDS_MATCH=0`
- 1208-token chunked prompt `ix state` (242 MB) byte-identical: `LONG_STATE_IDENTICAL=0`
- 8-token decode after 1208-token prompt IDs identical: `LONG_DECODE_IDS_IDENTICAL=0`
  (exercises local attention_all with `first=177>0` shared scores and global `dyn=1` split loop)
- `engine/check.py` final y error 0.7282; `engine/loss.py` engine 1.1171 vs ref 1.1144 nats,
  top-1 0.840, same top token 1.000, KL 0.00318.

## Engine A/B (`METAL-perf2-engine-attn-longsplit-ab`)
System was in a heavily throttled/contended state (~30 tok/s short decode vs normal ~66), but
paired BASE/NEW/NEW/BASE x3 still had NEW faster in 5 of 6 adjacent pairs:
```
pass1 BASE 27.5/30.9 tok/s (36.31/32.36 ms GPU) NEW 31.7/31.2 (31.49/32.02)
pass2 BASE 30.1/30.0 (33.24/33.34)             NEW 30.4/31.3 (32.91/31.91)
pass3 BASE 29.9/29.7 (33.40/33.68)             NEW 30.5/29.3 (32.81/34.15)
overall avg BASE 29.68 tok/s vs NEW 30.73 tok/s
```
Short-context A/B is noisy under contention; the long-context isolated hash-equal ABBA
(1.10-1.14x) and identical long-chunk state/IDs are the primary evidence. Expected long-context
saving on ix-lean's profile: ~10-13% of 6.4 ms attention_all = ~0.6-0.8 ms of 21.6 ms.

## Rebase onto `498ee5a` (thin expert merge) [M]
Rebased cleanly; re-verified against baseline `498ee5a` (`METAL-perf2-engine-newgate3-longsplit`):
`TRACE_IDENTICAL=0`, `IDS_MATCH=0`, `LONG_STATE_IDENTICAL=0` (1208-token state),
`LONG_DECODE_IDS_IDENTICAL=0`; `engine/check.py` final y error 0.7282, `engine/loss.py`
engine 1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000, KL 0.00318.

## 2. `#pragma clang loop unroll_count(2)` on attention_all score/V loops [M]

After the local-shared/global-split change, added `#pragma clang loop unroll_count(2)` to the
five attention_all phase-2 loops (local score, global score prefix/suffix, local V, global V).
Arithmetic/order unchanged; output hash-equal.

Output-hash-equal isolated ABBA (`attention_long_ab.swift`, base `08448e4`, 2 runs,
`METAL-perf2-attn-all-unroll2`):
```
run1: pos57 dyn0 40.46->39.58 us (1.022x), pos512 dyn0 54.32->48.26 (1.126x),
      pos1200 dyn0 88.66->76.68 (1.156x), pos1200 dyn1 105.97->91.50 (1.158x)
run2: pos57 dyn0 41.22->39.76 us (1.037x), pos512 dyn0 139.94->122.30 (1.144x),
      pos1200 dyn0 86.89->71.04 (1.223x), pos1200 dyn1 105.79->91.18 (1.160x)
HASH_OUT_EQUAL true for all eight
```
Reloading `rel`/`rscale` via explicit float4/ushort4 in attention_all rel/bias was hash-equal
but only 1.002-1.016x local / 0.973-0.993x global (`METAL-perf2-attn-relvec`); rejected.

Engine gates vs `08448e4` (`METAL-perf2-engine-attn-unroll2-gate`):
`TRACE_IDENTICAL=0`, `IDS_MATCH=0`, `LONG_STATE_IDENTICAL=0` (1208-token state),
`LONG_DECODE_IDS_IDENTICAL=0` (8 tokens after 1208-token prompt); `engine/check.py` final y
error 0.7282; `engine/loss.py` 1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000,
KL 0.00318.

Profiles:
- short decode (`METAL-perf2-engine-attn-unroll2-profile`): attention_all 1.074 -> **1.050 ms**
  (48x21.9us), 67.6 tok/s / 14.73 ms; short paired A/B (`...-ab`, 3 ABBA passes) essentially
  neutral: BASE avg 66.77 vs NEW 66.89 tok/s (isolated short gain 1.02-1.04x).
- long context (`METAL-perf2-engine-promptprofile-u2` vs `...-promptprofile-084`): final
  single-token `attention_all` at pos1196 **5.701 -> 4.935 ms** (`48 x 118.8 -> 102.8 us`,
  -13.4%), matching the isolated long-context 1.15-1.22x.

## 3. Raise loop unroll from 2 to 4 in attention_all and prompt attention [M]

Changed the five phase-2 `unroll_count(2)` pragmas to `unroll_count(4)` in both
`attention_all` and prompt `attention`. Outputs hash-equal in all isolated runs
(`METAL-perf2-attn-unroll4-all`, base `57f0c51`, 2 runs):
```
decode attention_all:
  pos57 dyn0  0.999-1.003x (neutral)
  pos512 dyn0 1.067-1.071x
  pos1200 dyn0 1.067-1.071x
  pos1200 dyn1 1.086-1.091x
prompt attention:
  pos384 dyn0  1.075-1.106x
  pos1100 dyn0 1.062-1.106x
  pos900 dyn1  1.097-1.110x
  pos1200 dyn1 1.107-1.107x
HASH_OUT_EQUAL true for all sixteen
```
Tried `unroll_count(8)` on top (`METAL-perf2-attn-unroll8-vs4`): decode pos57 regressed
0.960-0.969x and pos1200 only mixed 1.018-1.069x; prompt +1.032-1.046x; not adopted.

Engine gates vs `57f0c51` (`METAL-perf2-engine-attn-u4-gate`):
`TRACE_IDENTICAL=0`, `IDS_MATCH=0`, `LONG_STATE_IDENTICAL=0` (1208-token state 242 MB),
`LONG_DECODE_IDS_IDENTICAL=0`; `engine/check.py` final y error 0.7282; `engine/loss.py`
1.1171 vs ref 1.1144 nats, top-1 0.840, same top token 1.000, KL 0.00318.

Profiles (`METAL-perf2-engine-attn-u4-profile`, `...-promptprofile-u4`):
- short decode attention_all 1.035 -> **1.029 ms**, 67.3 tok/s / 14.78 ms, stages 15.699 ms
- long pos1196 attention_all **4.935 -> 4.407 ms** (48x91.8us, -10.7%, another -0.528 ms),
  prompt 1196 tokens 3.02 s.
