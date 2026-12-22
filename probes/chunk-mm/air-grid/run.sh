#!/bin/bash
# Compare compiler output offline. No engine process, model or GPU required.
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=probes/chunk-mm/air-grid
ref=8bee8341081ab60a396c910dbe3061c6425d3547
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
git show "$ref:engine/kernels/attention.metal" > "$out/attention.metal"
git show "$ref:engine/kernels/common.h" > "$out/common.h"
cmp "$out/common.h" engine/kernels/common.h

(
    cd lean/spec
    lean=(taskpolicy -b nice -n 19 "${LEAN:-$HOME/.elan/bin/lean}" -j 2)
    "${lean[@]}" --run ../../probes/chunk-mm/compact/Grid.lean > "$out/grid.txt"
    "${lean[@]}" "../../$dir/Address.lean" > "$out/address.txt"
)
python3 -B probes/chunk-mm/compact/check_grid.py engine "$out/attention.metal" "$out/grid.txt"
for theorem in compact skip cacheIndex shiftFits; do
    rg -Fx "'PromptAddress.$theorem' depends on axioms: [propext, Classical.choice, Quot.sound]" "$out/address.txt"
done

disassemble() {
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -I engine/kernels \
        -c "$1" -o "$out/$2.air"
    taskpolicy -b nice -n 19 xcrun metal-objdump --disassemble "$out/$2.air" > "$out/$2.ll"
}
disassemble "$out/attention.metal" old
disassemble engine/kernels/attention.metal current
python3 -B "$dir/check.py" "$out/old.ll" "$out/current.ll"
python3 -B "$dir/test_check.py" "$out/old.ll" "$out/current.ll"
