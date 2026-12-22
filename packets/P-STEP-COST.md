~~~text
id:         P-STEP-COST
track:      T-HW
module:     probes/chunk-mm/steps.swift
status:     claimed
owner:      ix-astra
depends:    none
produces:   Measure each short verification step without a paired reference or interpolation
ladder:     L4 [S] measured on real inputs. No engine changes.
acceptance: Support a single token and one-library timing. Keep paired comparisons. Measure GPU and wall costs for each step size from 1 through 8 [S] with all heads active.
branch:     pk/P-STEP-COST
~~~
