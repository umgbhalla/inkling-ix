~~~text
id:         E-STEP-GRID
track:      T-MODEL
module:     engine/Engine.swift in expert
status:     built
owner:      ix-astra
depends:    E-THIN-EXPERTS
produces:   Skip indirect dispatch for expert tile widths impossible at the active token count
ladder:     L4 [S] measured. Keep all routed experts, tile indices and arithmetic unchanged.
acceptance: Check distinct route ids and planner grid limits. Compare full state and all selected tokens at each width. Time short steps in both orders.
branch:     pk/E-STEP-GRID
~~~

## Bound

The router selects distinct experts per token (L24 [S]). This is also
the input condition in `plan.swift`. For a step with T tokens, one
expert can have at most T users. The planner selects the smallest
tile that fits each group of users. Thus a class of width W is empty
when T is at most W / 2 [S]. Keep the original grid and tile offsets
when passing over these classes. A step of 2 tokens [S] now issues
1 instead of 4 indirect dispatches [S] per expert matrix. The savings
are on the host. The planner and compute kernels are unchanged.

## Checks

The planner probe checks each skipped grid on the GPU. Cases include
all tokens using the same distinct expert set across the cutoffs at
2, 4 and 8 tokens [S]. It compared 15480 routed items [M] including
the maximum of 184 wide records [M]. No dimensions, payloads or
guard words differed.

Compiled the host from 9fa0eae [S] and the changed host into one
comparison binary, with separate engine instances and the same Metal
library and head table. Ran the paired step check with all heads active.
After every complete chunk, scratch, both caches, history, the output
ids and the last token matched. The inputs are the first 64 tokens [S]
of chat, prose and code. They cover each width from 2 through 8 [S].
Each pair alternates launch order. The reverse run starts with the
changed host. Exclude the first 2 steps [S] from timing.

| Input and first host | Width [S] | Old wall ms [M] | New wall ms [M] | Paired wall saving ms [M] |
|---|---:|---:|---:|---:|
| Chat, old | 2 | 29.819 | 28.463 | 1.021 |
| Chat, new | 2 | 30.422 | 29.258 | 1.135 |
| Prose, new | 2 | 29.875 | 28.821 | 0.934 |
| Code, new | 3 | 35.255 | 34.012 | 1.081 |
| Code, old | 6 | 48.812 | 48.531 | 0.288 |
| Prose, old | 7 | 54.783 | 53.241 | 1.540 |
| Chat, old | 8 | 55.996 | 53.718 | 1.547 |

Savings are medians of same-input differences. On chat at width 2 [S]
the paired GPU changes were +0.049 and -0.057 ms [M]. Trials at
widths 4 and 5 [S] overlapped CPU work and count only for equality.
See `probes/results/clean/ixperf-grid*`.
