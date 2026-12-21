~~~text
id:         P-BLOCK-GEMV
track:      T-WEIGHTS
module:     probes/weights
status:     claimed
owner:      ix-astra
depends:    none
produces:   a faster Metal decoder for the existing packed layout
ladder:     L1 [S] bitwise versus raw probe. No cspec claim.
acceptance: Compare with raw and naive kernels, identical output bits, same reduction and width tests.
branch:     pk/P-BLOCK-GEMV
~~~

Use the [prior gate](../probes/results/PERF2-IXLEAN-KERNELS.md) for adoption.
Report speed versus both baselines, including losses. No change to the model.
