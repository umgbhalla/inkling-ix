# ENGINE-PROMPT-ATTN — hoist dynamic/local branch in prompt `attention` kernel [M]

Date: 2026-12-22. Owner: ix-metal. File: `engine/kernels/attention.metal`, kernel
`attention` only (single-token decode uses `attention_all`, unchanged). Base: `origin/main`
`5533955` (new sum-order/head gate + attn_res lane+uv).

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

## Engine gates on `5533955`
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

## Rebase onto `3b7eaed` (drafting + kv-live/chain-live merges) [M]
Rebased cleanly; verified against baseline `3b7eaed`:
- `TRACE_IDENTICAL_VS_3B7=0`, 128/128 IDs match (`IDS_MATCH_3B7`), long 1208-token chunk
  `ix state` byte-identical (`LONG_STATE_IDENTICAL=0`, `METAL-perf2-engine-newgate2-trace`).
- `engine/check.py` final y error 0.7282; `engine/loss.py` engine 1.1171 vs ref 1.1144 nats,
  top-1 0.840, same top token 1.000, KL 0.00318.
- Decode unchanged as expected (kernel only runs for active.count > 1): 66.4 vs 66.6 tok/s
  baseline/new in the same clean run.
