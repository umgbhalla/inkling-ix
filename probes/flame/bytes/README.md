# Dispatch bytes for packed Instruct and the Red Hat drafter

Run `python3 probes/flame/bytes/ledger.py` from the repository root. It reads
the safetensors headers, the existing packed receipt, head metadata and recorded
expert routes. It checks tensor byte lengths, packed file identities, kernel
names, visits, taps, expert grids, output coverage and KV windows. It needs
no GPU. The source schedule is main at `d49b405` [S]. Recheck that schedule
if the host or shaders change.

| File in `build/` | Contents |
| --- | --- |
| `bytes.csv` | One row per encoded Metal dispatch, including empty indirect grids |
| `kernels.csv` | Sums by step, position and Metal function |
| `steps.csv` | Sums by step and position |
| `kv.csv` | Unique KV footprint and repeated loads across groups |

Use `--out DIR` for a second configuration. The defaults use the Instruct
and Red Hat weights under `~/models` and tables under `engine/build-instruct`.
Paths can be overridden with `--model`, `--draft` and `--build`.

## Totals

Positions, encoded counts and active dispatch counts are [S] for the stated
configuration. The last two columns are [E]. Time is all read and written
bytes divided by 510,000 B/us [E]. Each check covers the entire width.

| Step | Position | Encoded | Nonempty | Bytes | Floor ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain | 57 | 1382 | 1381 | 4,445,396,824 | 8.716 |
| plain | 1150 | 1382 | 1381 | 4,642,644,312 | 9.103 |
| check4 | 57 | 2596 | 2594 | 7,873,040,072 | 15.437 |
| check4 | 1150 | 2596 | 2594 | 8,140,504,264 | 15.962 |
| check8 | 57 | 3668 | 3572 | 11,255,192,760 | 22.069 |
| check8 | 1150 | 3668 | 3572 | 11,594,280,632 | 22.734 |
| draft | 57 | 121 | 121 | 780,187,316 | 1.530 |
| draft | 1150 | 121 | 121 | 792,057,524 | 1.553 |

The short plain estimate is 54.6 MB below the approximate 4.5 GB target [E].
Weights contribute 4,052,217,696 B [S, assuming one gathered row], tables
321,568,768 B [E], KV 11,206,656 B [S], and activation reads plus writes
60,403,704 B [S]. Longer attention adds 194,084,864 B of KV [S] plus more
relative projection weights and global score traffic. The check8 floor exceeds
the rough 19.6 ms goal [E]. At the short position the routed weights alone
are 6.069 GB NVFP4 and 1.158 GB MXFP8, and `lane_step` and `gemm_step`
weights add 2.061 and 1.009 GB respectively [S]. Those four terms
already exceed 10.29 GB [S].

Each check uses 288 lane-packed projections [S]. Their weight payload
is 2,060,562,432 B plus 4,177,920 B for the row maps [S]. Relative to the
earlier BF16 schedule at `14f6b62`, the net reduction is 511,610,880 B [S],
or 1.003 ms at the nominal rate [E]. The gate projection now follows
`query_chunk` in encode order, before the same barrier. The query grid
uses 512 threads per group [S]. Both changes preserve the byte count.

## Trace alignment

- Keys are `step,pos,index`. Index and target visits start at 0 [S].
  Outside visits use -1 [S]. Draft visits stay at -1 and `layer` identifies
  the drafter layer where applicable. Repeated kernels in a visit need
  their occurrence in encode order. A timestamp trace can omit empty grids.
  Keep a copy of the original index when filtering on `groups > 0`.
- `groups` is the product of grid dimensions. `threads` is the configured
  group size. A nonuniform grid can have a shorter last group.
  `attention_chunk` encodes 24 groups per token and 8 do work [S].
  The CSV includes dispatches, excluding barriers, setup and encoder changes.
- `plain` uses one owner, the packed schedule with `attention_ungated`,
  the late gate projection and `apply_gate`. Both positions fit the global
  block of 4096 rows [S]. The greedy screened head assumes a finite shortlist
  of 1 [E]. Set `--shortlist N` for a known normal count. The indirect gather
  encodes N groups and only ceil(N/2) do dots [S]. The fallback grid is empty.
  Overflow, invalid scores and uninstalled optional pipelines are out of scope.
- Both checks attach Red Hat. They keep the embedding, visits 40, 41 and 46,
  and the final hidden state [S]. Use `--no-taps` for a bare target replay.
  Each check scores all tokens using the dense head and its 10-row tail [S].
  The 512-thread `gemm_step` loads 8 input rows even at width 4 [S].
  Output stores cover active tokens only. The target uses the same route
  traces at both positions, so expert assignments for a different prompt are [E].
- `draft` is a separate `Drafter.start` command for the anchor plus 7 guesses
  [S]. By default `ready == pos` [E]. Use `--pending N` for 1 to 8 recently
  accepted features [S] to include `read(to:)` in this command. At the selected
  positions these fit one feature-ring segment. For 8 pending features the
  prefix adds 18 dispatches and 82,957,056 B [S]. Cold prompt ingestion and
  other command buffers are outside this step. The Red Hat configuration
  uses a sliding window of 1024 and 3 layers [S].

## Byte conventions

These are logical buffer footprints derived from source [S]. Total bus traffic,
cache effects and bandwidth floors are estimates [E]. The model charges each
used element once per dispatch, with matrix payloads charged per scheduled
tile and candidate rows charged once per selection. Cache hits across dispatches
can make a kernel faster than this nominal floor. Repeated loads within a
dispatch can make it slower. Concurrent kernel durations can overlap.

| Column | Included bytes |
| --- | --- |
| `read_weights` | Checkpoint rows, compressed dense payloads, scales, gains, biases, taps, selector codebooks |
| `read_kv` | Union of key and value cache rows read within this dispatch |
| `read_act` | Float scratch, scores, raw conv history, token IDs, shortlist controls, routed metadata and indirect grid arguments |
| `read_table` | Packed row targets, packed bases for plain and all bases for lane_step, FP8 lookup table, screened head with row errors, draft low-rank table |
| `written` | Device-buffer writes, including KV, scratch, planner padding and generated IDs |

The lookup charge is the full 1024 B per nonempty expert dispatch [E].
Draft candidate IDs can repeat across slots, so candidate payloads are [E].
Immediate Swift arguments, threadgroup memory, register traffic and cache-line
rounding are excluded. An empty indirect grid still reads 12 B [S] of grid
arguments. The planner writes the full 72 B per tile [S]. The thin consumer
reads the expert, count and only the active indices.

For plain attention the current row stays in threadgroup memory and is written
to cache. Previous rows cost 4096 B per K/V pair [S]. For checks, `kv_store`
runs first and the query windows overlap. Per-token device scores occupy
distinct addresses. The companion `kv.csv` counts repeated KV requests by
query group before caching. At position 1150 the width 8 check covers
206,864,384 B of distinct cache rows and requests 1,644,822,528 B across
groups [S]. Do not add both columns.

## Expert reconciliation

For 44 NVFP4 visits, 8 selected experts and both projections [S], the header gives

```text
codes and block scales   44 * 8 * 2304 * (1152 + 144 + 576 + 72) = 1,576,599,552 B
per-expert maxima        44 * 8 * 2 * 4                          =         2,816 B
shared denominators      44 * 2 * 4                              =           352 B
dispatch weight sum                                                1,576,602,720 B
```

Prorating each denominator by 8/128 gives 22 B and exactly the
1,576,602,390 B in `spec/01-model.md` [S]. Every active projection reads
the scalar in full, explaining the 330 B difference [S]. MXFP8 agrees at
262,766,592 B [S]. Including scratch, lookup tables and writes raises
`expert_nvfp4` to 1,585,211,232 B [E].

The recorded width 8 NVFP4 routes contain 1184 distinct visit-expert pairs
and 1355 tiles [S]. At width 4 both counts are 811 [S]. The planner splits
5 to 8 users into a quad plus the remainder [S]. Each tile reads the weights
again. The width 8 indirect class is encoded with zero groups [S].

Source entry points are `engine/Engine.swift` (encode, visit, attention,
expert and head paths), `engine/Table.swift`, `engine/Drafter.swift`, their
Metal kernels in `engine/kernels/` and `probes/megakernel/ix-metal/routes*.txt`.
