#!/bin/bash
# Build only in the caller's scratch directory.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=${1:?pass a scratch directory}
src=probes/weights/row-window
metal=(taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -I engine/kernels)
"${metal[@]}" -c engine/kernels/dense.metal -o "$out/dense.air"
"${metal[@]}" -c "$src/window.metal" -o "$out/window.air"
taskpolicy -b nice -n 19 xcrun metallib "$out/dense.air" "$out/window.air" -o "$out/rows.metallib"
taskpolicy -b nice -n 19 clang++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -fobjc-arc \
    -framework Foundation -framework Metal "$src/bench.mm" -o "$out/rows"
