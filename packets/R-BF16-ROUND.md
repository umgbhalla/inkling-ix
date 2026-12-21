~~~text
id:         R-BF16-ROUND
track:      T-REF
module:     ref/ixref/formats.py
status:     claimed
owner:      ix-astra
depends:    none
produces:   Reduce temporary allocations in CPU nearest-even BF16 rounding
ladder:     L4 [S] numerical reference. Preserve every tested float word. No exact-engine claim.
acceptance: Compare stored words at ties and adjacent values. Preserve float32 outputs and input ownership. Measure representative shapes.
branch:     pk/R-BF16-ROUND
~~~
