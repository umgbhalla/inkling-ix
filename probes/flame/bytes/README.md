# Dispatch bytes for packed Instruct and the Red Hat drafter

Run `python3 probes/flame/bytes/ledger.py` from the repository root. It reads
the safetensors headers, the existing packed receipt, head metadata and recorded
expert routes. It checks tensor byte lengths, packed file identities, kernel
names, visits, taps, expert grids, output coverage and KV windows. It needs
no GPU. The source schedule is main at `d157e2d` [S]. Recheck that schedule
if the host or shaders change.

| File in `build/` | Contents |
| --- | --- |
| `bytes.csv` | One row per encoded Metal dispatch, including empty indirect grids |
| `kernels.csv` | Sums by step, position and Metal function |
| `steps.csv` | Sums by step and position |
| `kv.csv` | Unique KV footprint and repeated loads across groups |

Use `--out DIR` for a second configuration. The defaults use the Instruct
and Red Hat weights under `~/models` and tables under `engine/build-instruct`.
Paths can be overridden with `--model`, `--draft` and `--build`. `--step` and
`--pos` pick one target step. `--trace FILE` takes the output of
`cut ... list` for that step and uses its real expert picks and shortlists.
Without it both are assumed. The column `estimate` names what is assumed in
a row [E]. It is empty when every count of the row is exact [S].

## Totals

Positions, encoded counts and active dispatch counts are [S] for the stated
configuration. The last two columns are [E]. Time is all read and written
bytes divided by 510,000 B/us [E]. Each check covers the entire width.

| Step | Position | Encoded | Nonempty | Bytes | Floor ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain | 57 | 1250 | 1249 | 4,442,705,752 | 8.711 |
| plain | 1150 | 1250 | 1249 | 4,639,953,240 | 9.098 |
| plain | 1160 | 1250 | 1249 | 4,640,296,280 | 9.099 |
| check4 | 57 | 2380 | 2374 | 7,265,188,608 | 14.245 |
| check4 | 1150 | 2380 | 2374 | 7,503,023,360 | 14.712 |
| check4 | 1160 | 2380 | 2374 | 7,503,412,480 | 14.713 |
| check8 | 57 | 3464 | 3360 | 10,643,496,032 | 20.870 |
| check8 | 1150 | 3464 | 3360 | 10,923,447,904 | 21.419 |
| check8 | 1160 | 3464 | 3360 | 10,923,898,464 | 21.419 |
| draft | 57 | 121 | 121 | 780,187,316 | 1.530 |
| draft | 1150 | 121 | 121 | 792,057,524 | 1.553 |
| draft | 1160 | 121 | 121 | 792,057,524 | 1.553 |

At position 57 the weights of a plain token are 4,052,217,696 B [S, assuming one
gathered row], tables 321,568,768 B [E], KV 11,206,656 B [S], and activation
reads plus writes 57,712,632 B [S]. In a check of 8 the routed weights alone are
6.069 GB NVFP4 and 1.158 GB MXFP8 with the recorded routes [E]. The projections
in lanes add 2.061 GB and the other dense matrices 0.093 GB [S].

Each check uses 288 lane-packed projections [S]: 240 `lane_step` and 48
`lane_step_wo_conv`, which also does the short conv and saves its input. The
head reads its 5-bit table once for all tokens (`head_screen_matrix`), then
gathers the BF16 rows of each token's shortlist [S].

## Trace alignment

- Keys are `step,pos,index`. Index and target visits start at 0 [S].
  Outside visits use -1 [S]. Draft visits stay at -1 and `layer` identifies
  the drafter layer where applicable. Repeated kernels in a visit need
  their occurrence in encode order. A timestamp trace can omit empty grids.
  Keep a copy of the original index when filtering on `groups > 0`.
- `groups` is the product of grid dimensions. `threads` is the configured
  group size. A nonuniform grid can have a shorter last group.
  The CSV includes dispatches, excluding barriers, setup and encoder changes.
- `plain` uses one owner, the packed schedule with `attention_ungated`, or
  `attention_ungated_wide` from 128 rows on, and `windowed_wo_gated`. All
  positions fit the global block of 4096 rows [S]. All steps are greedy and
  assume a finite shortlist of 1 per token [E]. Set `--shortlist N` for a known
  count, or `--trace`. The indirect gather encodes N groups and only ceil(N/2)
  do dots [S]. The fallback grids are empty. Overflow, invalid scores and
  uninstalled optional pipelines are out of scope.
- Both checks attach Red Hat. They keep the embedding, visits 40, 41 and 46,
  and the final hidden state [S]. Use `--no-taps` for a bare target replay.
  `gemm_step`, `lane_step` and `head_screen_matrix` load 8 input rows even at
  width 4 [S]. Output stores cover active tokens only. Without `--trace` the
  target uses the same recorded routes at all positions [E].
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
runs first and the query windows overlap. Local visits keep their scores in
threadgroup memory. Global visits write them per token to distinct addresses. The companion `kv.csv` counts repeated KV requests by
query group before caching. At position 1160 the width 8 check covers
207,192,064 B of distinct cache rows and requests 1,647,443,968 B across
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
