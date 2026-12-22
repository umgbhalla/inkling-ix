~~~text
id:         E-PLAN-TILES
track:      T-MODEL
module:     engine/kernels/moe.metal plan_experts
status:     claimed
owner:      ix-astra
depends:    none
produces:   Reduce repeated router reads when forming expert tiles
ladder:     L4 [S] measured. Preserve the order and contents of every active tile and all indirect grids.
acceptance: Check tile ordering, class counts, padding and indirect grids over short and long chunks. Measure paired GPU time and compare full engine state.
branch:     pk/E-PLAN-TILES
~~~
