~~~text
id:         E-STEP-GRID
track:      T-MODEL
module:     engine/Engine.swift in expert
status:     claimed
owner:      ix-astra
depends:    none
produces:   Skip indirect dispatch for expert tile widths impossible at the active token count
ladder:     L4 [S] measured. Keep all routed experts, tile indices and arithmetic unchanged.
acceptance: Check distinct route ids and planner grid limits. Compare full state and all selected tokens at each width. Time short steps in both orders.
branch:     pk/E-STEP-GRID
~~~
