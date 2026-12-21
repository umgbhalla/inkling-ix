~~~text
id:         P-TILE-CHECK
track:      T-HW
module:     probes/chunk-mm
status:     claimed
owner:      ix-astra
depends:    none
produces:   Check every expert plan entry and dispatch size against a CPU partition
ladder:     L4 [S] measured on production planner with deterministic inputs.
acceptance: Include overlapping class boundaries, longest real chunk, tail users, shuffled ids, unique coverage and padding. Reject incorrect slot pitches.
branch:     pk/P-TILE-CHECK
~~~
