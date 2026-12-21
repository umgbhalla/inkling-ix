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
