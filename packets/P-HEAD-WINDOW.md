~~~text
id:         P-HEAD-WINDOW
track:      T-WEIGHTS
module:     probes/weights/head-window
status:     built
owner:      ix-astra
depends:    P-ROW-WINDOW
produces:   Test row windows against the tiled verification projection.
ladder:     Measured agreement with the current Metal projection. No CPU parity claim.
acceptance: Compare logits and greedy IDs at verifier widths 4 and 8 [S], including untouched padding and the vocabulary tail. Isolate mapping and storage costs.
branch:     pk/P-HEAD-WINDOW
~~~

[Evidence and reproduction](../probes/weights/head-window/README.md)
include the [fragment proof](../probes/weights/head-window/Fragment.lean),
layout controls, logit and guard comparisons, and paired full steps.
The new layout is limited to the probe.
