~~~text
id:         E-DENSE
track:      T-MODEL
module:     engine/kernels/dense.metal
status:     claimed
owner:      ix-astra
depends:    none
produces:   speed up dense BF16 projection while preserving the ordered reduction
ladder:     L4 [S] numerical prototype. Report reference gaps. No exact-engine claim.
acceptance: Compare rounded and unrounded rows, saved greedy IDs, full traces and paired decode.
branch:     pk/E-DENSE
~~~
