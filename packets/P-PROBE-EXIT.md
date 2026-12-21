~~~text
id:         P-PROBE-EXIT
track:      T-HW
module:     probes/harness
status:     built
owner:      ix-astra
depends:    none
produces:   Reliable failed-launch metadata for ixprobe
ladder:     Measurement infrastructure only. No numerical change.
acceptance: Failed launches cannot be clean. Preserve actual command status, arguments, repeats and cleanup.
branch:     pk/P-PROBE-EXIT
~~~

The original missing-executable fixture produced an empty report, marked
clean, with a successful runner status. It now marks the run dirty,
writes a diagnostic and returns 127 [M]. The non-executable case returned
126 [M]. A command path containing spaces failed with 7 [M] on the first
repeat and succeeded on the next. The runner kept the first failure and
removed both scratch directories and the CPU lease.

Checked with `bash -n probes/harness/ixprobe`,
`python3 probes/harness/test_exit.py`, and
`python3 probes/harness/test_lease.py`. Fixtures use private temp roots.
