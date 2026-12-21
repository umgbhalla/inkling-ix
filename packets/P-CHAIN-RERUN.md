~~~text
id:         P-CHAIN-RERUN
track:      T-HW
module:     probes/chunk-mm
status:     claimed
owner:      ix-astra
depends:    none
produces:   Make the order probes safe to run with current and historical engine libraries
ladder:     L4 [S] measured GPU order on this device. No engine changes.
acceptance: Use correct grid widths and tile layouts. Separate concurrent outputs. Test all activation fraction bits and a failing library guard.
branch:     pk/P-CHAIN-RERUN
~~~
