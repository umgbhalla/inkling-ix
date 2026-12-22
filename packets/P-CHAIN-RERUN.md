~~~text
id:         P-CHAIN-RERUN
track:      T-HW
module:     probes/chunk-mm
status:     built
owner:      ix-astra
depends:    none
produces:   Make the order probes safe to run with current and historical engine libraries
ladder:     L4 [S] measured GPU order on this device. No engine changes.
acceptance: Use correct grid widths and tile layouts. Separate concurrent outputs. Test all activation fraction bits and a failing library guard.
branch:     pk/P-CHAIN-RERUN
~~~

## Checks

The original probes used a group for each dense row. The paired gemv would
read and write past the end with that grid. The probes now select the known
row and tile layouts by kernel name. They reject a missing dense entry
point before starting a dispatch. Both probes exited with status 2 [M] on
the incomplete test library.

Concurrent copies now write separate output regions. The dense and expert
measurements check each copy against the corresponding single-token result.
The engine matrices use the same pitch for inputs and outputs. Probe inputs
exercise all 23 fraction bits [S] in the f32 activations.

| Library source [S] | Comparison results [M] |
|---|---:|
| 59eed52, original tiles | 17 of 17 matched |
| a8a95cf, wide and narrow | 17 of 17 matched |
| 76f6242, small kernels and wide records last | 17 of 17 matched |

The tested dense and expert code from 76f6242 [S] was compiled from the
unchanged dense file at 4a261ad [S] and the revised planner. See the
README for the paired timings. The full-fraction mixed test and both
lane layouts passed. Original logs remain separate.
