~~~text
id:         P-SHARED-LEASE
track:      T-HW
module:     probes/harness
status:     built
owner:      ix-astra
depends:    none
produces:   Repository-wide ixprobe leases with checkout-local measurement reports
ladder:     Measurement infrastructure only. No numerical change.
acceptance: Prove contention and release between linked worktrees. Preserve independent checkouts and reports.
branch:     pk/P-SHARED-LEASE
~~~

The old runner started a second CPU command in a linked worktree while
the primary lock was held. The same fixture now returns the busy exit
status 3 [M] for CPU, GPU and memory. After release the linked command
read its live PID from the primary checkout, then the harness removed
the lease. Reports stayed local. Independent repositories and standalone
copies kept their own locks. Paths with spaces were included.

Checked with `bash -n probes/harness/ixprobe` and
`python3 probes/harness/test_lease.py`. The fixture runs only small shell
commands with private lease directories. It records no benchmark timings.
