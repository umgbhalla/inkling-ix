#!/bin/bash
# Builds cut-check against main engine/ sources.
# CUT_CHUNK512=1 CUT_OUT=build/chunk512 builds the prompt-chunk-512 lab.
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../../../.. && pwd)"
e="$root/engine"
src="${ENGINE_SRC:-$root/engine}"
out="${CUT_OUT:-build}"
if [[ ! -f "$src/Engine.swift" ]]; then
  echo "missing Engine.swift at $src (set ENGINE_SRC)" >&2
  exit 1
fi
mkdir -p "$out"

python3 - "$src/Engine.swift" "$out/Engine.swift" <<'PY'
import sys
s = open(sys.argv[1]).read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a))
    s = s.replace(a, b)
sub('private var enc: MTLComputeCommandEncoder!', 'private var enc: Cut!')
sub('enc = cb.makeComputeCommandEncoder(descriptor: pass)!', 'enc = Cut(cb.makeComputeCommandEncoder(descriptor: pass)!)')
sub('enc.setComputePipelineState(pipes[kernel]!)', 'enc.start(kernel); enc.setComputePipelineState(pipes[kernel]!)', 2)
sub('profile?.add(matrix.split(separator: ".").suffix(2).joined(separator: "."))', 'enc.matrix = matrix.split(separator: ".").suffix(2).joined(separator: ".")')
s = s.replace('drafter.keep(enc,', 'drafter.keep(enc.real,').replace('drafter.read(enc,', 'drafter.read(enc.real,')
open(sys.argv[2], 'w').write(s)
PY
python3 variants.py "$out/Engine.swift"

python3 kernel_variants.py "$src/kernels" "$out/kern"
rm -rf "$out/air" && mkdir -p "$out/air"
for f in "$out"/kern/*.metal; do
  exact=()
  if [[ "$(<"$f")" == *'#include "gumbel.h"'* ]]; then exact=(-ffp-contract=off); fi
  taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math ${exact[@]+"${exact[@]}"} -I "$out/kern" -I "$src/kernels" -Wall -Wno-unused-variable -c "$f" -o "$out/air/$(basename "$f" .metal).air"
done
xcrun metallib "$out"/air/*.air -o "$out/ix.metallib"
ln -sfn "$(cd "$e/build-instruct" && pwd)/packed" "$out/packed"
ln -sfn "$(cd "$e/build-instruct" && pwd)/head_table" "$out/head_table"
ln -sfn "$(cd "$e/build-instruct" && pwd)/lanes" "$out/lanes"

taskpolicy -b nice -n 19 swiftc -O -j "${SWIFT_JOBS:-1}" Cut.swift main.swift "$out/Engine.swift" "$src"/{Weights,Profile,Table,Draft,Drafter}.swift -o "$out/cut"
taskpolicy -b nice -n 19 swiftc -O -j "${SWIFT_JOBS:-1}" Cut.swift prompt.swift "$out/Engine.swift" "$src"/{Weights,Profile,Table,Draft,Drafter}.swift -o "$out/prompt"
shasum -a 256 "$out/cut" "$out/prompt" "$out/ix.metallib" "$out/Engine.swift" variants.py kernel_variants.py prompt.swift
