~~~text
id:         P-NVFP4-GEMV
track:      T-WEIGHTS
module:     probes/weights
status:     built
owner:      ix-astra
depends:    none
produces:   cold NVFP4 expert GEMV and packed read baseline
ladder:     Measured probe only [M], probe order, compare every bit to CPU. No CUDA or cspec claim.
acceptance: Use official routed weights. Verify output words against scalar-order CPU and compare paired sweeps.
branch:     pk/P-NVFP4-GEMV
~~~

Use refmath Q1, Q3, Q6 [S] shapes and CPU reference dequantization.
Preserve 64 [S] accumulation lanes, order within each lane and the serial
lane sum. Time real weights for 8 [S] experts per layer across a working set
larger than cache. Report both matrix types and the read-only comparison.

Bitwise equality against all 294912 [M] pre-rounding results from real
routed inputs. The [paired run](../probes/weights/experts/preliminary.txt)
was flagged for external CPU activity. Its provisional W13 / W2 [S]
throughput was 386 / 345 GB/s [M] versus 287 / 248 GB/s [M] for the paired
kernel and 476 / 488 GB/s [M] for reads. No raw-speed claim.
[Method](../probes/weights/experts/README.md).

Clean repeat supersedes provisional timing. W13 and W2 [S] reached
392.27 and 348.17 GB/s [M], respectively. All words matched.
See [the raw run](../probes/weights/experts/clean.txt).
