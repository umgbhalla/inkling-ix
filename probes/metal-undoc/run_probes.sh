#!/bin/bash
# Run inside probes/harness/ixprobe lease. All binaries built under taskpolicy nice.
set -u
TD=/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode
echo "=== float_control ==="; timeout 10 $TD/float_control
echo "=== float_speed ==="; timeout 10 $TD/float_speed
echo "=== mpp relaxed ==="
for v in relaxed_false relaxed_true; do
  for shape in "1024 1024 1024 5" "2048 2048 2048 2" "4096 4096 4096 1"; do
    set -- $shape
    timeout 10 $TD/mpp_bench_arg $TD/mpp_$v.metallib $1 $2 $3 $4
  done
done
echo "=== storage ==="; timeout 10 $TD/storage_probe 256 10
echo "=== queue ==="; timeout 10 $TD/queue_probe
echo "=== archive cold (B) ==="; timeout 15 $TD/ba_cold cold $TD/archive_b.metallib $TD/unused.metalarchive 64
echo "=== archive create (A) ==="; timeout 15 $TD/ba_arch archive $TD/archive_a.metallib $TD/archive_a.metalarchive 64
echo "=== archive use (A) ==="; timeout 15 $TD/ba_use use $TD/archive_a.metallib $TD/archive_a.metalarchive 64
