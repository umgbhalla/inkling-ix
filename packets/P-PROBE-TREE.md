~~~text
id:         P-PROBE-TREE
track:      T-HW
module:     probes/harness
status:     claimed
owner:      ix-astra
depends:    none
produces:   Keep CPU work launched by a measured command in the measured process tree
ladder:     L4 [S] measurement plumbing only. Keep the existing CPU and GPU thresholds.
acceptance: Prove that high-CPU grandchildren are excluded from external contention while equally busy external processes still invalidate a sample. Keep nested and external engine gates.
branch:     pk/P-PROBE-TREE
~~~
