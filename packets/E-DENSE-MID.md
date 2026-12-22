~~~text
id:         E-DENSE-MID
track:      T-MODEL
module:     engine/kernels/dense.metal and Engine.gemv
status:     claimed
owner:      ix-astra
depends:    none
produces:   Reduce dense projection time above the short-step boundary
ladder:     L4 [S] measured. Keep the existing per-tile chains, input order and rounding boundaries.
acceptance: Compare all padded values, unrounded and rounded outputs, and larger prompt state against the prior kernels. Measure full verification steps, prefill, and single-token behavior.
branch:     pk/E-DENSE-MID
~~~
