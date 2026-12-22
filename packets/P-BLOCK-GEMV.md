~~~text
id:         P-BLOCK-GEMV
track:      T-WEIGHTS
module:     probes/weights
status:     built
owner:      ix-astra
depends:    none
produces:   a faster Metal decoder for the existing packed layout
ladder:     Measured probe only [M], bitwise versus raw probe. No cspec claim.
acceptance: Compare with raw and naive kernels, identical output bits, same reduction and width tests.
branch:     pk/P-BLOCK-GEMV
~~~

Use the [prior gate](../probes/results/PERF2-IXLEAN-KERNELS.md) for adoption.
Report speed versus both baselines, including losses. No change to the model.

CPU cancellation check, exhaustive and mixed-width GPU unpack, and all
raw comparisons passed. Both paired runs had external CPU load. The
[results and logs](../probes/weights/blockgemv/README.md) show a faster
decoder than the previous packed kernel, but the estimated weighted time
still exceeds raw. Do not adopt for the default path.
