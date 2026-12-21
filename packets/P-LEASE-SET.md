~~~text
id:         P-LEASE-SET
track:      T-HW
module:     probes/harness
status:     built
owner:      ix-astra
depends:    none
produces:   Request multiple probe leases with one command
ladder:     Measurement infrastructure only. No numerical change.
acceptance: Never run with a partial set. Watch the blocking label, release partial claims on contention and clean up after failure.
branch:     pk/P-LEASE-SET
~~~

## Behavior

A model run can use `--lease gpu,mem`. An isolated CPU benchmark can
reserve the GPU as well with `--lease cpu,gpu,mem`. Each resource uses
the same directory as its single-label callers. Attempt the deduplicated
set in fixed order. If a later label is busy, release earlier claims
before watching the blocking label. Check idleness and attempt the full
set again after every wake. The runner records the requested labels.

Recheck the PID before clearing a dead holder and let only one waiter
reclaim it at once. Release only labels still held by this runner.
Stop on interruption so a second cleanup cannot delete a successor's
lease.

## Evidence

The original runner started a command with a requested memory lease
already held. It treated the list as an unrelated directory. In the
private fixture, holding any requested label now blocked execution and
left all other labels free. The blocking label changed from memory to
GPU. Final release to child start took 0.128 and 0.101 s [M] in the
first and extended tests. Opposite request orders serialized after
recovering a dead holder. Duplicate labels, failure and termination
left no locks behind. Invalid sets returned status 2 [M].

A live linked-worktree smoke test saw the same PID in all 3 leases
[M] and verified that it was the command's parent. No model was loaded.
Shell syntax and all 5 harness test scripts passed [M], including
`test_lease_set.py`. Existing load and contamination thresholds remain
in force.
