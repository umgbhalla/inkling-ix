#!/bin/bash
# Produce isolated libraries and a common host for this historical A/B test.
set -euo pipefail
cd "$(dirname "$0")/../../.."
ref=87faa94f22f2dde48c13cbae40f58d981df338d1
edit="$PWD/probes/chunk-mm/residual-grid/candidate.diff"
out=$(cd "${1:?pass an empty scratch directory}" && pwd)
mkdir "$out/old" "$out/test" "$out/source"
git archive "$ref" engine probes/chunk-mm/encode.swift probes/chunk-mm/steps.swift | tar -x -C "$out/source"
if [[ -n "${IX_HEAD_TABLE:-}" ]]; then
    test -f "$IX_HEAD_TABLE/meta.json"
    for variant in old test; do
        ln -s "$(cd "$IX_HEAD_TABLE" && pwd)" "$out/$variant/head_table"
    done
fi
cd "$out/source"
metal=(taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable)
for f in engine/kernels/*.metal; do
    "${metal[@]}" -c "$f" -o "$out/old/$(basename "$f" .metal).air"
done
taskpolicy -b nice -n 19 xcrun metallib "$out/old/"*.air -o "$out/old/ix.metallib"

# Apply only inside the newly extracted source tree. Verify both results.
patch -s -p1 < "$edit"
test "$(git hash-object engine/Engine.swift)" = 921f6999bcc4bad71bea8d46f81b03ab5946a7ec
test "$(git hash-object engine/kernels/stream.metal)" = c461a09abc295a9ca2126862b4625e80f747ff9c
for obj in "$out/old/"*.air; do
    if [[ $(basename "$obj") != stream.air ]]; then ln "$obj" "$out/test/"; fi
done
"${metal[@]}" -c engine/kernels/stream.metal -o "$out/test/stream.air"
taskpolicy -b nice -n 19 xcrun metallib "$out/test/"*.air -o "$out/test/ix.metallib"
swift=(taskpolicy -b nice -n 19 swiftc -O -j 2)
common=(engine/Weights.swift engine/Profile.swift engine/Engine.swift engine/Draft.swift engine/Drafter.swift)
for name in encode steps; do
    "${swift[@]}" "${common[@]}" "probes/chunk-mm/$name.swift" -o "$out/$name"
done
