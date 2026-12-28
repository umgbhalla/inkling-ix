# Costs inside the real step

`cut` is the engine with one change: every dispatch goes through `Cut.swift`, which can list it or leave it out.
`build.sh` makes it by patching a copy of `engine/Engine.swift` by text. It stops when a patch no longer fits.

~~~text
taskpolicy -b nice -n 19 bash engine/build.sh engine/build-instruct
taskpolicy -b nice -n 19 bash probes/flame/cut/build.sh
probes/flame/cut/final.sh plain        # then check4, check8
~~~

`final.sh` lists the step, leaves out one kind of kernel at a time against the full step, joins both with the bytes
of `../bytes/ledger.py` and writes `../out/final-STEP.{csv,svg,txt}`. Each burst is its own process. `cut` stops itself
at 1.9 s of GPU time. The times are medians of paired steps in both orders [M], the bytes are [S].

## What differs from the engine

The kernels, their order, their grids and their barriers are those of the engine. These things differ:

- **No drafter.** The features that a check stores for the drafter (`draft_keep`) are not in the step.
- **Arguments.** The engine prepares its checks for any position and keeps their arguments in a buffer. `cut` encodes
  them in place for one position.
- **Prompt.** Only the last 256 tokens before the step are read (`CUT_READ`). Older cache rows are zero. A global visit
  still reads them, so the bytes are the same, but the picks of the experts can differ from those after the whole text.
- **Frozen picks, in `leave` and `stop` only.** Without a kernel the tokens would pick other experts, and the head would
  keep another number of rows. So one full step records the expert picks, tiles and grids after `route` or `route_short`,
  and the counts and grids after `head_compact`. Every later step of both arms copies them back at those points: one more
  barrier and one to four tiny dispatches per visit, and one more barrier in the head. The router and the planner still
  run as one kernel in checks, as in the engine. The copies cancel in the difference, but the full step of `leave` is a
  little slower. The total of a flame graph comes from `list`, which has no copies.
- **A left out kernel leaves its old output**, from the full step before. It is real data, but the next kernel finds
  nothing new in its caches. A stage without any kernel also loses its barrier.

`list` also prints the expert picks and the length of the head's shortlist. With them the ledger counts the tiles and
rows of this very step instead of those of a recorded one.

`pair` and `matrix` compare candidate kernels, see `variants.py`. `timeline.py` reads the output of `stop`.
