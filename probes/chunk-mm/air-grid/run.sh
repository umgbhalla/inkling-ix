#!/bin/bash
# Compare compiler output offline. No engine process, model or GPU required.
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=probes/chunk-mm/air-grid
src=probes/chunk-mm/compact
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
(
    cd lean/spec
    lean=(taskpolicy -b nice -n 19 "${LEAN:-$HOME/.elan/bin/lean}" -j 2)
    "${lean[@]}" --run "../../$src/Grid.lean" > "$out/grid.txt"
    "${lean[@]}" "../../$dir/Address.lean" > "$out/address.txt"
)
for theorem in compact skip cacheIndex shiftFits; do
    rg -Fx "'PromptAddress.$theorem' depends on axioms: [propext, Classical.choice, Quot.sound]" "$out/address.txt"
done

disassemble() {
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable \
        -I "$(dirname "$1")" -c "$1" -o "$out/$2.air"
    taskpolicy -b nice -n 19 xcrun metal-objdump --disassemble "$out/$2.air" > "$out/$2.ll"
}

check_pair() {
    local label="$1" engine="$2"
    local ref="$out/$label/engine/kernels/attention.metal"
    echo "Checking $label grid"
    "$src/reference.sh" "$engine" "$out/$label"
    python3 -B "$src/check_grid.py" "$engine" "$ref" "$out/grid.txt"
    disassemble "$ref" old
    disassemble "$engine/kernels/attention.metal" current
    python3 -B "$dir/check.py" "$out/old.ll" "$out/current.ll"
    python3 -B "$dir/test_check.py" "$out/old.ll" "$out/current.ll"
}

git archive 87faa94f22f2dde48c13cbae40f58d981df338d1 engine/Engine.swift \
    engine/kernels/{attention.metal,common.h} | tar -x -C "$out"
check_pair historical "$out/engine"
check_pair live "${1:-engine}"
