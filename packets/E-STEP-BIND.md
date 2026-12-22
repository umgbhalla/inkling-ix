~~~text
id:         E-STEP-BIND
track:      T-MODEL
module:     engine/Engine.swift in groups and each
status:     built
owner:      ix-astra
depends:    E-STEP-GRID
produces:   Bind each shared pipeline and argument set only once across the active tokens
ladder:     L4 [S] measured. Preserve the dispatch order, active range, profile stages and token offsets.
acceptance: Test every short width and large prefill against the old host. Check raw state and output ids. Measure wall time and GPU time separately. Keep only measured gains.
branch:     pk/E-STEP-BIND
~~~

## Host work

A call to `groups` or `each` dispatches the same pipeline and arguments
for the whole active range. The first token binds its buffers normally.
For each remaining token update just the scratch offsets. They are
absolute byte offsets from the start of the Metal buffer. Weights,
other buffers and inline arguments do not change inside this loop.
The original dispatch order and group sizes stay the same. An empty
range still does no work.

## Checks

Compared with 7ed320c [S] using both host classes in one program, with
separate engine instances. Both used the same library built at 0e9ba72
[S] and the same table. Checked scratch, both caches, history, the
generated ids and the last token after each complete step. All widths
from 1 through 8 [S] and widths 16 and 29 [S] matched.

A separate prompt check repeated 151 chat tokens 8 times [S]. Both
orders matched across all 1208 positions, 4 whole chunks of 256 tokens
and a final 184-token chunk [M]. Only the last position requested an
output. Other CPU work overlapped both checks. Exclude their times.

## Timings

The paired step comparison runs every output head. Alternate execution
order, omit the first 2 pairs [S] and take the median of new minus old
wall time within pairs. These measurements include encode through GPU
completion. The compare itself is outside the timer. The clean raw
samples live under `probes/results/clean/ixperf-bind1*` [S].

| Input | Width [S] | Old first, change ms [M] | New first, change ms [M] |
|---|---:|---:|---:|
| Chat | 1 | -0.024 | |
| Chat | 2 | -0.132 | -0.698 |
| Prose | 2 | -0.555 | |
| Code | 2 | | +0.133 |
| Code | 3 | -0.726 | |
| Prose | 4 | -1.674 | -1.188 |
| Chat | 5 | -1.002 | |
| Code | 6 | -2.302 | |
| Prose | 7 | -2.975 | |
| Code | 8 | -4.670 | |
| Code | 16 | -6.125 | -5.095 |
| Chat | 29 | +24.635 | -13.833 |

The short inputs contain 64 tokens [S]. The larger widths use the full
input. Empty cells have no clean trial in that order. The benefit at
width 2 [S] is small and mixed. The paired GPU change at width 8 [S]
was -0.009 ms [M]. The improvement is in host work. The longest
chat run has only 3 timed pairs [M] and substantial GPU clock drift.
It does not establish a stable end-to-end gain at that width.
