#!/bin/bash
# Build only in the caller's scratch directory.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=$(cd "${1:?pass an empty scratch directory}" && pwd)
ref=96a29c748b2626eb7dd8b903f6b95e59a9710649
mkdir "$out/pinned"
git archive "$ref" engine/kernels/{dense.metal,common.h} | tar -x -C "$out/pinned"
kernels="$out/pinned/engine/kernels"
src=probes/weights/head-window
metal=(taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -I "$kernels")
"${metal[@]}" -c "$kernels/dense.metal" -o "$out/dense.air"
"${metal[@]}" -c "$src/step.metal" -o "$out/step.air"
taskpolicy -b nice -n 19 xcrun metallib "$out/dense.air" "$out/step.air" -o "$out/head.metallib"
taskpolicy -b nice -n 19 clang++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -fobjc-arc \
    -framework Foundation -framework Metal "$src/bench.mm" -o "$out/head"
