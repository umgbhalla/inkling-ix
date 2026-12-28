#!/bin/bash
# Builds our own cut binary, Engine.swift copies and ix.metallib. Engine sources are read-only.
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../../../.. && pwd)"
e="$root/engine"
mkdir -p build

python3 - "$e/Engine.swift" build/Engine.swift <<'PY'
import sys
s = open(sys.argv[1]).read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a))
    s = s.replace(a, b)
sub('private var enc: MTLComputeCommandEncoder!', 'private var enc: Cut!')
sub('enc = cb.makeComputeCommandEncoder(descriptor: pass)!', 'enc = Cut(cb.makeComputeCommandEncoder(descriptor: pass)!)')
sub('enc.setComputePipelineState(pipes[kernel]!)', 'enc.start(kernel); enc.setComputePipelineState(pipes[kernel]!)')
sub('profile?.add(matrix.split(separator: ".").suffix(2).joined(separator: "."))', 'enc.matrix = matrix.split(separator: ".").suffix(2).joined(separator: ".")')
sub('Sampling.bind(sampling, kernel, enc,', 'Sampling.bind(sampling, kernel, enc.real,')
s = s.replace('drafter.keep(enc,', 'drafter.keep(enc.real,').replace('drafter.read(enc,', 'drafter.read(enc.real,')
open(sys.argv[2], 'w').write(s)
PY
python3 variants.py build/Engine.swift

# Own disposable kernel copies plus stock kernels -> build/ix.metallib.
python3 kernel_variants.py "$e/kernels" build/kern
rm -rf build/air && mkdir -p build/air
for f in build/kern/*.metal; do
  exact=()
  if [[ "$(<"$f")" == *'#include "gumbel.h"'* ]]; then exact=(-ffp-contract=off); fi
  taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math ${exact[@]+"${exact[@]}"} -I "$e/kernels" -Wall -Wno-unused-variable -c "$f" -o "build/air/$(basename "$f" .metal).air"
done
xcrun metallib build/air/*.air -o build/ix.metallib
ln -sfn "$(cd "$e/build-instruct" && pwd)/packed" build/packed
ln -sfn "$(cd "$e/build-instruct" && pwd)/head_table" build/head_table

taskpolicy -b nice -n 19 swiftc -O -j 2 Cut.swift main.swift build/Engine.swift "$e"/{Weights,Profile,Table,Draft,Drafter}.swift -o build/cut
shasum -a 256 build/cut build/ix.metallib build/Engine.swift variants.py kernel_variants.py
