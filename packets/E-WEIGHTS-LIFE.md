~~~text
id:         E-WEIGHTS-LIFE
track:      T-MODEL
module:     engine/Weights.swift
status:     claimed
owner:      ix-astra
depends:    none
produces:   Release the mapped checkpoint with the final Metal buffer reference
ladder:     L4 [S] engine. Preserve valid model outputs and arithmetic.
acceptance: Exercise owner lifetimes and repeated load/release. Keep greedy IDs and full prompt trace unchanged.
branch:     pk/E-WEIGHTS-LIFE
~~~
