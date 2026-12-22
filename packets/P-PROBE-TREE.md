~~~text
id:         P-PROBE-TREE
track:      T-HW
module:     probes/harness
status:     built
owner:      ix-astra
depends:    none
produces:   Keep CPU work launched by a measured command in the measured process tree
ladder:     L4 [S] measurement plumbing only. Keep the existing CPU and GPU thresholds.
acceptance: Prove that high-CPU grandchildren are excluded from external contention while equally busy external processes still invalidate a sample. Keep nested and external engine gates.
branch:     pk/P-PROBE-TREE
~~~

## Check

The sampler already walked the parent chain of an engine, but it excluded
only the runner and its immediate children from the CPU maximum. Running a
CPU benchmark through a launcher could therefore invalidate its own sample.

The private process snapshot puts a hot worker before its parents and
uses distinct CPU values. Before the change, the nested case was dirty
at 99.9% CPU [M]. Afterwards the largest outside process was 12.5% [M]
and that case was clean. A simultaneous external worker at 95.2% [M]
still invalidated the run. A missing parent also kept the 80.1% process
external [M]. The thresholds and historical measurements are unchanged.

The harness tests for overlap, command status, wakeup, checkout isolation
and grouped leases all passed [M]. These are sampler and lifecycle tests.
They use private fixtures and do not time engine work.
