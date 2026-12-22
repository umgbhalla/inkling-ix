~~~text
id:         E-RES-GRID
track:      T-MODEL
module:     engine residual mixing
status:     rejected
owner:      ix-astra
depends:    E-LONG-GRID
produces:   Test packing independent attention residual groups into one dispatch.
ladder:     No arithmetic changes. Compare with the previous GPU implementation [M].
acceptance: Match hidden values, cache and scratch bytes, greedy tokens, short steps, long prompts and tails. Time both orders with ixprobe.
branch:     pk/E-RES-GRID
~~~

[Candidate patch, measurements and reproduction](../probes/chunk-mm/residual-grid/README.md).
Rejected for the engine. Encoding became cheaper, but submitted wall time
increased in both orders. The patch applies only to a temporary source tree.
