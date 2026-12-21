~~~text
id:         P-PROBE-OVERLAP
track:      T-HW
module:     probes/harness
status:     claimed
owner:      ix-astra
depends:    none
produces:   Flag concurrent engines outside the benchmark process tree
ladder:     Measurement infrastructure only. No numerical change.
acceptance: Detect another engine even with low CPU, exclude nested children of this run and retain existing gates.
branch:     pk/P-PROBE-OVERLAP
~~~
