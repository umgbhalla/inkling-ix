#!/bin/bash
# Run build.sh first. Use the same private scratch root. Never patch a checkout.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=$(cd "${1:?pass the scratch directory}" && pwd)
ref=96a29c748b2626eb7dd8b903f6b95e59a9710649
probe="$PWD/probes/weights/head-window"
table=$(cd "${IX_HEAD_TABLE:?set the original CPU-generated head table directory}" && pwd)
test -f "$table/meta.json"
test -f "$out/step.air"
mkdir "$out/source" "$out/base" "$out/linear" "$out/packed" "$out/tables"
git archive "$ref" engine probes/chunk-mm/steps.swift | tar -x -C "$out/source"
cd "$out/source"
for src in common.h dense.metal; do cmp "engine/kernels/$src" "$out/pinned/engine/kernels/$src"; done
for f in engine/kernels/*.metal; do
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable \
        -c "$f" -o "$out/base/$(basename "$f" .metal).air"
done
taskpolicy -b nice -n 19 xcrun metallib "$out/base/"*.air -o "$out/base/ix.metallib"
taskpolicy -b nice -n 19 xcrun metallib "$out/base/"*.air "$out/step.air" -o "$out/linear/ix.metallib"
ln "$out/linear/ix.metallib" "$out/packed/ix.metallib"
for layout in base linear packed; do ln -s "$table" "$out/$layout/head_table"; done
python3 -B "$probe/prepare.py" "$out"
taskpolicy -b nice -n 19 swiftc -O -j 2 engine/Weights.swift engine/Profile.swift "$out/Engine.swift" \
    engine/Draft.swift engine/Drafter.swift "$out/steps.swift" -o "$out/steps"
