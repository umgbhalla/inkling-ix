~~~text
id:         P-LEASE-WAKE
track:      T-HW
module:     probes/harness
status:     built
owner:      ix-astra
depends:    none
produces:   Event-driven wake on lease release
ladder:     Harness timing only. No numerical change.
acceptance: Wait for the named lease, recheck idleness and ownership, honor max wait, measure handoff.
branch:     pk/P-LEASE-WAKE
~~~

## Handoff

Watch the held lease directory for deletion or rename on macOS. Register
the event before checking whether the path still refers to the same
directory. After wake, recheck the idle gate, take the lease with mkdir
and recheck the gate. A missing helper or unsupported watch falls back
to timed retries. Bound each wait by the time remaining.

In a private copy, the CPU lease was held by the test process. Time from
release to the child starting fell from 4.909 s to 0.094 s [M]. A second
handoff with an unrelated GPU lease released first took 0.094 s [M]
after CPU release. No GPU work was submitted.

`test_wait.py` checks that an unrelated release cannot start the child,
a pre-registration release returns promptly, and an idle failure or a
missing helper with a held lease returns status 3 [M] without overwriting
previous output. The latter checks used a 1 s [S] wait. `test_lease.py`,
`test_exit.py` and `bash -n probes/harness/ixprobe` passed.
