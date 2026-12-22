~~~text
id:         P-ROW-WINDOW
track:      T-WEIGHTS
module:     probes/weights/row-window
status:     claimed
owner:      ix-astra
depends:    none
produces:   Offline test of a per-row BF16 exponent window with whole-row fallback.
ladder:     Measure bit equality with existing Metal GEMV. No production arithmetic changes or CPU parity claim.
acceptance: Compare the recovered words and GEMV bits, report actual stored bytes and clean paired timing on real dense weights. Separate decoding from row ordering.
branch:     pk/P-ROW-WINDOW
~~~
