~~~text
id:         P-THIN-STEPS
track:      T-HW
module:     probes/chunk-mm
status:     claimed
owner:      ix-astra
depends:    none
produces:   Measure thin prompt kernels at model shapes and compare against identical CPU-checked order
ladder:     L4 [S] hardware performance under a bitwise equality check against f88f664 [S].
acceptance: Use fixed instructions and ids, compare every output to the stock kernel, record isolated timing and a repeated whole-engine step.
branch:     pk/P-THIN-STEPS
~~~
