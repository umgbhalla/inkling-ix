~~~text
id:         P-AIR-GRID
track:      T-HW
module:     probes/chunk-mm/air-grid
status:     built
owner:      ix-astra
depends:    P-CHUNK-COMPACT
produces:   Offline check of prompt attention addressing in compiled Apple IR.
ladder:     Compare the compiled variants under the declared address rules. No final machine-code claim.
acceptance: Show the group map, validate the integer rewrite, compare the remaining operations, and reject changed fixtures.
branch:     pk/P-AIR-GRID
~~~

[Run and interpret the check](../probes/chunk-mm/air-grid/README.md).
The proof covers integer identities. The recognizer compares the compiled
instruction bodies and metadata and rejects altered fixtures. Neither
component runs during inference.
