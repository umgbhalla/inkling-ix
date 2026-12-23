~~~text
id:         P-PROBE-GPUCLOCK
track:      T-HW
module:     probes/harness
status:     draft
owner:      ix-metal
not built, not run
depends:    none
produces:   Optional gpu_clock field in ixprobe receipts
ladder:     Measurement infrastructure only. No numerical change.
acceptance: gpu_clock is populated only when IX_GPU_CLOCK names an executable helper; empty otherwise; helper failure never changes clean, reasons or exit status.
branch:     pk/P-PROBE-GPUCLOCK
~~~

## Why

A clean timing run can still land in a lower GPU performance state. The receipts record
wall and GPU time, CPU load, AC and GPU idle before/after, but no GPU clock state. The
private reader is designed separately as `PV-GPUCLOCK` in `ix-apple-private` behind
feature `private-apple`; this packet only carries its one-line result.

## Change

`ixprobe` reads the optional `IX_GPU_CLOCK` environment variable. When it names an
executable helper, ixprobe starts the helper before `t0` and waits up to 2 s for the
helper to create `$IX_SCRATCH/clock.ready`. After the measured command exits, ixprobe
creates `$IX_SCRATCH/clock.stop`, waits up to 2 s for the helper to exit, and reads the
first line of `$IX_SCRATCH/clock.out`. It appends one metadata line:

`gpu_clock=<opaque one-line value>`

or `gpu_clock=` when no helper is configured, the helper fails, or it produces no
output. The helper is a child of ixprobe and is excluded from `max_other_cpu` by the
existing ancestry rule. It takes no lease, is killed by the cleanup trap, and is not
part of the clean decision. `clean`, `reasons`, the exit status, the trace and all
existing metadata fields are unchanged.

The helper protocol is private-helper agnostic: `helper READY STOP OUT`. It creates
`READY` after taking its baseline sample, waits for `STOP`, writes one line to `OUT`,
and exits. All IOReport code lives only in `ix-apple-private` behind feature
`private-apple`.

## Checks

`bash -n probes/harness/ixprobe` and `python3 probes/harness/test_clock.py` cover:
- no `IX_GPU_CLOCK`: `gpu_clock=` is empty and the run stays clean;
- a fake helper writing compact JSON: the exact value appears in metadata and the run
  stays clean;
- a failing helper: the field stays empty and the run stays clean with exit 0;
- a helper that never becomes ready: ixprobe times out, kills it, leaves the field
  empty, and does not change the verdict.
