#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
e=../../../../engine
tmp=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
python3 - "$e/kernels/stream.metal" "$tmp" <<'PY'
import sys
from pathlib import Path
s=Path(sys.argv[1]).read_text()
# All source reductions and softmax arithmetic come from the single-query engine kernel.
p=s[s.index('kernel void attn_res_norm('):]
p=p[:p.index('    threadgroup float partN[8];')]
p=p.replace('kernel void attn_res_norm(', 'kernel void residual_MODE(')
p=p.replace('device const ushort *w [[buffer(2)]], device float *out [[buffer(3)]]',
            'device float *u [[buffer(2)]], device float *out [[buffer(3)]]')
assert 'device float *u ' in p
assert 's += float2(a * a, b * b);' in s
for mode in ('separate','fused'):
    header='#include "common.h"\n'
    header+=next(line for line in s.splitlines() if line.startswith('struct ResArgs '))+'\n'
    tail=Path('norm.metal').read_text()
    op='sum + v * v' if mode=='separate' else 'fma(v, v, sum)'
    text=header+tail.replace('// RESIDUAL PREFIX',p).replace('SQUARE_ADD',op).replace('MODE',mode)
    Path(sys.argv[2],mode+'.metal').write_text(text)
PY
for name in stream separate fused; do
    src="$tmp/$name.metal"
    flags=()
    if [[ $name == stream ]]; then src="$e/kernels/stream.metal"; else flags=(-ffp-contract=off); fi
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math ${flags[@]+"${flags[@]}"} -I "$e/kernels" -c "$src" -o "$tmp/$name.air"
done
taskpolicy -b nice -n 19 xcrun metallib "$tmp"/*.air -o "$tmp/norm.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" main.swift -o "$tmp/norm"
mv "$tmp/norm" "$tmp/norm.metallib" .
