#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
kernels=../../../../engine/kernels
mkdir -p build
tmp=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
python3 - "$tmp" <<'PY'
import sys
from pathlib import Path
out=Path(sys.argv[1])
s=Path('block.metal').read_text()
for r in (1,2):
    for u in range(1,9):
        s+=f'''
template [[host_name("block_{r}_{u}")]] kernel void block_expert<{u},{r}>(
    device const uint2 *, device const uchar *, device const float *, device const float *,
    device const Job *, device const Input *, device float *, constant Params &,
    device const float *, device const float *, device const float *, uint2, uint);
'''
p=Path('../../ix-metal/expert_read_probe.metal').read_text()
s+=p[p.index('constant uint WARM_FLOAT4'):]
(out/'block.metal').write_text(s)
PY
python3 prepare.py "$tmp/main.swift"
taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -ffp-contract=off -I "$kernels" -c "$tmp/block.metal" -o "$tmp/block.air"
taskpolicy -b nice -n 19 xcrun metallib "$tmp/block.air" -o "$tmp/block.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" "$tmp/main.swift" -o "$tmp/block"
mv "$tmp/block" "$tmp/block.metallib" build/
