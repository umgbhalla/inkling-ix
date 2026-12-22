#!/bin/bash
# Use a fresh output directory. Do not touch engine/build or load a model.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=${1:?pass an empty scratch directory}
out=$(cd "$out" && pwd)
src=probes/chunk-mm/compact
mkdir "$out/base" "$out/compact" "$out/shared"
git show 8bee834:engine/kernels/attention.metal > "$out/base/attention.metal"
(cd lean/spec && taskpolicy -b nice -n 19 "${LEAN:-$HOME/.elan/bin/lean}" -j 2 --run "../../$src/Grid.lean") | tee "$out/grid.txt"
python3 -B "$src/check_grid.py" engine "$out/base/attention.metal" "$out/grid.txt"

compile_metal() {
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -I engine/kernels -c "$1" -o "$2"
}
for file in engine/kernels/*.metal; do
    if [ "$file" != engine/kernels/attention.metal ]; then
        compile_metal "$file" "$out/shared/$(basename "$file" .metal).air"
    fi
done
compile_metal "$out/base/attention.metal" "$out/base/attention.air"
compile_metal engine/kernels/attention.metal "$out/compact/attention.air"
for layout in base compact; do
    taskpolicy -b nice -n 19 xcrun metallib "$out/shared"/*.air "$out/$layout/attention.air" -o "$out/$layout/ix.metallib"
    if [[ -n "${IX_HEAD_TABLE:-}" ]]; then
        test -f "$IX_HEAD_TABLE/meta.json"
        ln -s "$(cd "$IX_HEAD_TABLE" && pwd)" "$out/$layout/head_table"
    fi
done
swift=(taskpolicy -b nice -n 19 swiftc -O -j 2)
common=(engine/Weights.swift engine/Profile.swift engine/Engine.swift engine/Draft.swift engine/Drafter.swift)
"${swift[@]}" "$src/pair.swift" -o "$out/pair"
"${swift[@]}" "${common[@]}" probes/chunk-mm/steps.swift -o "$out/steps"
"${swift[@]}" "${common[@]}" engine/tests/attention_grid.swift -o "$out/attention_grid"
# Use the same host with both libraries to isolate routing and GPU time.
"${swift[@]}" "${common[@]}" engine/main.swift -o "$out/compact/ix"
cp "$out/compact/ix" "$out/base/ix"
