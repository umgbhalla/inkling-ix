~~~text
id:         P-NVFP4-GEMV
track:      T-WEIGHTS
module:     probes/weights
status:     claimed
owner:      ix-astra
depends:    none
produces:   cold NVFP4 expert GEMV and packed read baseline
ladder:     L1 [S] probe order, compare every bit to CPU. No CUDA or cspec claim.
acceptance: Use official routed weights. Verify output words against scalar-order CPU and compare paired sweeps.
branch:     pk/P-NVFP4-GEMV
~~~

Use refmath Q1, Q3, Q6 [S] shapes and CPU reference dequantization.
Preserve 64 [S] accumulation lanes, order within each lane and the serial
lane sum. Time real weights for 8 [S] experts per layer across a working set
larger than cache. Report both matrix types and the read-only comparison.
