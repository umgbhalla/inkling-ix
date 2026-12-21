~~~text
id:         P-TILE-CHECK
track:      T-HW
module:     probes/chunk-mm
status:     built
owner:      ix-astra
depends:    P-CHAIN-ORDER, planner layout in a531bbe [S]
produces:   Check every expert plan entry and dispatch size against a CPU partition
ladder:     L4 [S] measured on production planner with deterministic inputs.
acceptance: Include overlapping class boundaries, longest real chunk, tail users, shuffled ids, unique coverage and padding. Reject incorrect slot pitches.
branch:     pk/P-TILE-CHECK
~~~

## Check

The planner groups tokens by expert. Each token has 8 distinct expert ids [S].
The regression input repeats disjoint groups for 25, 25, 9, 5 tokens, then
12 groups of 16 tokens [S]. The GPU requests 136 wide records and 8 narrower
records [M]. On c52aa7c [S] the arrays overlapped in slots 128 through 135 [S].
The original layout check measured 8 overwritten records [M].

The maximum case has 7 groups of 25 tokens and 9 groups of 9 tokens [S].
It reaches 184 wide records [M], the capacity in a531bbe [S]. The fixed
layout puts the wide class last. The check compares each class's grid,
expert id, item order, user count, repeated padding and untouched storage
with the CPU partition.

Clean checks with the fixed planner and E-HEAD-ORDER on this machine:

- 15080 routed items [M], including shuffled and concentrated input,
  all width transitions and the maximum case. No differences [M].
- 20195 results and 14044377 padding words [M] checked by verify.swift,
  including the small dense and expert kernels. No differences [M].
- The same scalar test also passed the previous wide and narrow kernels
  with E-HEAD-ORDER. The planner check rejects the old overlapping layout.

Run both probes as described in probes/chunk-mm/README.md.
