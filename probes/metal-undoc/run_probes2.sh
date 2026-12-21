#!/bin/bash
set -u
TD=/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode
echo "=== float_tiny ==="; timeout 10 $TD/float_tiny
echo "=== float_contract ==="; timeout 10 $TD/float_contract
echo "=== bfloat_mma ==="; timeout 10 $TD/bfloat_mma
echo "=== mpp bfloat ==="
for shape in "1024 1024 1024 5" "2048 2048 2048 2"; do set -- $shape; timeout 10 $TD/mpp_bench_bf16 $TD/mpp_bf16.metallib $1 $2 $3 $4; done
echo "=== overlap ==="; timeout 15 $TD/overlap_probe
echo "=== io ==="; timeout 15 $TD/io_probe
echo "=== step ==="; timeout 15 $TD/step_probe
