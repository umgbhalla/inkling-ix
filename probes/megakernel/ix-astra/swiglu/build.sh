#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
e=../../../../engine
tmp=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
# Generate a dedicated first-projection kernel for each format. The original
# kernels and all operations through the shared parts barrier stay unchanged.
python3 - "$e/kernels/moe.metal" "$tmp/trial.metal" <<'PY'
from pathlib import Path
import sys
src=Path(sys.argv[1]).read_text()
finish=Path('finish.metal').read_text()
assert 'act[i] = '+finish.split('y[i] = ')[1].split(';')[0]+';' in src
trial='#include "moe.metal"\n'
for fmt in ('nvfp4','mxfp8'):
    name='expert_'+fmt
    start=src.index('kernel void '+name+'(')
    end=src.index('\n}',start)+2
    body=src[start:end]
    cut=body.index('    if (lane == 0) {')
    assert body[cut:]=='''    if (lane == 0) {
        sum = 0;
        for (uint i = 0; i < 8; i++) sum += part[tid + i];
        y[out] = bf(sum);
    }
}'''
    body=body[:cut].replace('kernel void '+name, 'kernel void fused_'+fmt)
    assert body.count('uint group [[')==1
    body=body.replace('uint group [[','device const float *gamma [[buffer(9)]],\n                         uint group [[')
    trial+=body+finish
Path(sys.argv[2]).write_text(trial)
PY
taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -Wall -I "$e/kernels" -c "$tmp/trial.metal" -o "$tmp/trial.air"
taskpolicy -b nice -n 19 xcrun metallib "$tmp/trial.air" -o "$tmp/pair.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" "$e/Weights.swift" main.swift -o "$tmp/pair"
mv "$tmp/pair" "$tmp/pair.metallib" .
