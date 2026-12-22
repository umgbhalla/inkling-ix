~~~text
id:         E-ATTN-GRID
track:      T-MODEL
module:     Engine.attentionChunk and engine/kernels/attention.metal query and attention
status:     claimed
owner:      ix-astra
depends:    none
produces:   Dispatch all prompt query and attention heads by token in one grid per stage
ladder:     L4 [S] measured. No change to position functions, reductions, cache reads or rounding.
acceptance: Preserve query scaling, relative bias, ring indexing and summation order. Compare state across partial chunks, cache wrap and the global scaling threshold. Measure prompt costs.
branch:     pk/E-ATTN-GRID
~~~
