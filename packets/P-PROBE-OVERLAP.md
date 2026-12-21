~~~text
id:         P-PROBE-OVERLAP
track:      T-HW
module:     probes/harness
status:     built
owner:      ix-astra
depends:    none
produces:   Flag concurrent engines outside the benchmark process tree
ladder:     Measurement infrastructure only. No numerical change.
acceptance: Detect another engine even with low CPU, exclude nested children of this run and retain existing gates.
branch:     pk/P-PROBE-OVERLAP
~~~

## Why

A direct engine run overlapped another pane's GPU lease. Both engines
used little host CPU. The idle gate checked before and after a run and
the sampler kept only the busiest CPU process. Neither identified the
second engine while the command was running.

Read parent IDs from the existing process snapshot. Look for executables
named `ix`, including temporary builds outside the checkout. Walk each
parent chain to exclude the probe itself and nested shell commands.
Retain the top CPU measurement and append any external engine PIDs.
For a GPU run, mark the overlap dirty. For CPU or memory runs, require
both an external engine and GPU use above the idle threshold in the
same sample. The exit status still describes command success. This
does not detect a renamed binary or a job between samples.

## Checks

The old runner labeled a synthetic external engine clean with CPU use
of 1.2% [S] behind an unrelated process at 12.5% [S]. The same case now
records `other_engine`. The nested case stays clean. A separate sample
at 95.2% CPU [S] still triggers the existing CPU rule. A CPU measurement
overlapping a busy GPU is also flagged. A real CPU loader probe recorded
the external engine at 97% and 100% GPU [M].

`bash -n probes/harness/ixprobe` and all of `test_overlap.py`,
`test_wait.py`, `test_lease.py`, and `test_exit.py` passed.

Also tested a native program named `ix` under a directory containing
spaces. Its PID was flagged when it ran alongside the probe. When
launched only by a shell within the probe, the run stayed clean.
