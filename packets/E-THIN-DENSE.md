~~~text
id:         E-THIN-DENSE
track:      T-MODEL
module:     engine/kernels/dense.metal
status:     claimed
owner:      ix-astra
depends:    none
produces:   Measure and improve small-batch dense matrix steps without changing accumulation
ladder:     L4 [S] measured performance. Preserve all FMA and final fold orders.
acceptance: Check the three model widths and boundary token counts against the reference. Measure GPU and end-to-end verification time. Keep a faster variant only if the order and all results match.
branch:     pk/E-THIN-DENSE
~~~
