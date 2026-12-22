~~~text
id:         E-STEP-SCREEN
track:      T-MODEL
module:     engine/kernels/head_screen.metal and Engine.encode
status:     claimed
owner:      ix-astra
depends:    none
produces:   Reuse packed rows across short verification steps
ladder:     L4 [S] measured. Preserve the scalar summation order, interval endpoints and final selection.
acceptance: Compare both bounds for every row and token. Check control flags, fallbacks, complete state and generated ids. Measure individual and full verification steps for short widths.
branch:     pk/E-STEP-SCREEN
~~~
