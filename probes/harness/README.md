# ixprobe

Polite, verifiable measurement runner. See the header of `ixprobe` for usage.

~~~text
idle gate (load < 3, GPU util ≤ 5%) ─▶ lease (gpu|cpu|mem, one holder) ─▶ bounded run (timeout, private scratch)
  ─▶ load trace every 0.5 s ─▶ contamination check (other process > 60% CPU, GPU still busy 15 s after)
  ─▶ cleanup (scratch deleted even on crash, lease released, disk delta checked) ─▶ results/clean/<id>/run-k.*
~~~

Env knobs: IX_LOAD_MAX, IX_GPU_IDLE_MAX, IX_OTHER_CPU_MAX. Other agents: take the same lease before GPU benchmarks.

All linked Git worktrees use the primary checkout's `probes/.lease`.
The report stays in the invoking checkout under `probes/results/clean`.
Standalone copies without Git metadata keep local leases.

Run `python3 probes/harness/test_lease.py` to check contention and release
in a temporary repository. It runs only small shell commands.

On macOS, ixprobe watches the requested lease directory with kqueue.
A release triggers a fresh idle check and an atomic attempt to take
the lease. Timed retries still handle stale holders, a busy system,
and hosts without the Python helper. The remaining `--max-wait` budget
limits each wait. Run `python3 probes/harness/test_wait.py` to check
handoff, unrelated releases, and timeout behavior in a private copy.

The runner executes the command and arguments after `--` literally.
Use `bash -c` explicitly for shell expressions. When a command fails,
ixprobe marks the run dirty, finishes the requested repetitions, and
returns the first failed command's status. Check the metadata separately
for unrelated CPU or GPU load.

| Exit status [S] | Meaning |
|---|---|
| 0 | All commands succeeded. Check each run's clean flag. |
| 2 | Invalid options or missing command. |
| 3 | The idle or lease wait expired. |
| 126 | The program could not be executed. |
| 127 | The program or its interpreter was missing. |

A program can also return any of these statuses. See the recorded exit
reason and output for that run. Test with `python3 probes/harness/test_exit.py`.
