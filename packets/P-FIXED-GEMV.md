~~~text
id:         P-FIXED-GEMV
track:      T-WEIGHTS
module:     probes/weights
status:     built
owner:      ix-astra
depends:    none
produces:   fixed-width Metal GEMV with raw exception blocks
ladder:     Measured probe only [M], bitwise versus raw probe. No cspec claim.
acceptance: All output bits must match. Test full head and dense shapes, report time and storage.
branch:     pk/P-FIXED-GEMV
~~~

Use the existing adoption gate. Full head and dense time must be at most
0.85 [S] times raw. Retain the original 64 [S] independent scalar chains.
Restore exception weights before the multiply.

All 3 [M] clean paired sweeps passed the bit checks. Dense and head
each failed the repeated fixed-width adoption gate. The paired raw kernel
improved dense time in every run. [Evidence](../probes/weights/blockgemv/FIXED.md).
