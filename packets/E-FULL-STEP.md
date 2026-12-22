~~~text
id:         E-FULL-STEP
track:      T-MODEL
module:     engine/Engine.swift output selection
status:     claimed
owner:      ix-astra
depends:    none
produces:   Measure when an exact dense output matrix is faster than a shared interval screen
ladder:     L4 [S] measured. The exact output must keep every chain, rounding boundary and tie break.
acceptance: Compare raw logits and row tails with scalar gemv. Test ties, selected ids, state and adaptive generation against the current screen. Require a measured improvement before switching any width.
branch:     pk/E-FULL-STEP
~~~
