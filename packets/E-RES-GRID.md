~~~text
id:         E-RES-GRID
track:      T-MODEL
module:     engine residual mixing
status:     claimed
owner:      ix-astra
depends:    E-LONG-GRID
produces:   Pack independent attention residual groups into one dispatch.
ladder:     No arithmetic changes. Compare with the previous GPU implementation [M].
acceptance: Match hidden values, cache and scratch bytes, greedy tokens, short steps, long prompts and tails. Time both orders with ixprobe.
branch:     pk/E-RES-GRID
~~~
