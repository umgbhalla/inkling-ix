~~~text
id:         P-AIR-FMA
track:      T-HW
module:     probes/chunk-mm/air-grid
status:     built
owner:      ix-astra
depends:    P-AIR-GRID
produces:   Keep the historical compiled comparison and check both live layouts after arithmetic changes.
ladder:     Research only. Do not treat optionally fused and required fused operations as equivalent.
acceptance: Both revision pairs pass their own checks. Reject changed arithmetic and addresses. Compare actual old and new state and interleaved speed.
branch:     pk/P-AIR-FMA
~~~

[Reference generation](../probes/chunk-mm/air-grid/README.md) and
[interleaved hardware comparison](../probes/chunk-mm/air-grid/rounding.md).
The earlier grid change and the later rounding change have separate checks.
