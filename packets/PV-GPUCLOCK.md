~~~text
id:         PV-GPUCLOCK
track:      T-PRIV
module:     ix-apple-private
status:     draft
owner:      ix-metal
not built, not run
depends:    none
produces:   ix-apple-private/src/main.rs + Cargo.toml behind feature private-apple
ladder:     Measurement only. No numerical or engine change.
acceptance: read-only unprivileged IOReport helper; emits compact JSON with GPUPH, GPU_CLTM, throttler deltas; no sudo or system changes; default build excludes the binary.
branch:     pk/PV-GPUCLOCK
~~~

## Why

`ixprobe` receipts need the GPU performance state beside a run so a slow phase marks
itself. IOReport is a private Apple interface, so its code stays in this quarantined
crate behind feature `private-apple` and is never linked into `ixprobe` or the engine.

## What it reads

`ixpriv-gpuclock` dlopens `/usr/lib/libIOReport.dylib`, copies only the `GPU Stats`
group, creates one subscription, and uses the unprivileged sample/delta API already
recorded in `probes/results/PRV-02.md` [M]. It reads:
- `GPU Performance States / GPUPH` state residency (`OFF, P1..P15`) [M]
- `CLTM-induced GPU Performance States / GPU_CLTM` residency [M]
- `GPU Throttler Counters`: `Throttle Counter HWPI/DPE/Misc/IVDM/Total` deltas and
  `IVDM: Max Throttle Percent` end value [M]

No channel exposes GPU MHz directly, so the helper records state residency and does not
invent a MHz number. It does not read privileged `AMC Stats`, raw GPU counters, or any
entitlement-gated interface. No sudo, no SIP change, no system settings, no writes.

## Protocol

`ixpriv-gpuclock READY STOP OUT`: subscribe, take baseline sample, write `READY`, poll
for `STOP` every 10 ms, take end sample, compute delta, write one compact JSON line to
`OUT`, exit. The 10 ms wait is idle polling in a child process excluded from
`max_other_cpu`; sampling itself happens only at the two bracket points. On any failure
it exits nonzero and writes nothing.

The default crate build has no binary: the `ixpriv-gpuclock` target requires feature
`private-apple`. Build under the shared CPU lease with
`taskpolicy -b nice -n 19 mbx cargo build --features private-apple -j 2`.

## Checks

After the CPU control: build with feature `private-apple`; run the four plain 300-token
runs (no drafter) with `IX_GPU_CLOCK=.../ixpriv-gpuclock`, two after 60 s load (stop if
thermal state exceeds nominal/fair) and two cool. Verify populated `gpu_clock=` and no
change to `clean`; slow runs should show lower GPUPH state or nonzero CLTM/IVDM.
