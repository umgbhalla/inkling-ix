# ix-apple-private

Quarantined, read-only private Apple API research. Everything here is behind the Cargo
feature `private-apple` and is never linked into the engine or default probes.

`ixpriv-gpuclock READY STOP OUT` is the optional helper for `P-PROBE-GPUCLOCK`:

- dlopens `/usr/lib/libIOReport.dylib`; no sudo, no system settings, no writes.
- subscribes only to the unprivileged `GPU Stats` group.
- takes a baseline sample, writes `READY`, waits for `STOP`, takes an end sample,
  computes the delta, and writes one compact JSON line to `OUT`.
- records `GPUPH` state residency, `GPU_CLTM` residency, throttler counter deltas and
  the end `IVDM: Max Throttle Percent` value. It records performance states, not an
  invented MHz value.
- exits nonzero on any failure; the caller leaves its optional field empty.

Build (only with the private feature, under the CPU lease):

```sh
taskpolicy -b nice -n 19 mbx cargo build --features private-apple -j 2
```
