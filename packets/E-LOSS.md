~~~text
id:         E-LOSS
track:      T-MODEL
module:     engine/loss.py
status:     claimed
owner:      ix-astra
depends:    none
produces:   Score the trace without reading unused visit arrays into memory
ladder:     L4 [S] engine validation. Keep the original matrix product and reductions.
acceptance: Measure real and repeated fixtures, compare every log-probability and preserve reported metrics.
branch:     pk/E-LOSS
~~~
