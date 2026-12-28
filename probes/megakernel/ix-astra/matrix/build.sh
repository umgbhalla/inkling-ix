#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
kernels=${1:-../../../../../inkling-ix-check-step/engine/kernels}
rg -q 'uint width \[\[threads_per_threadgroup\]\]' "$kernels/attention.metal"
mkdir -p build
tmp=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
for f in "$kernels"/{attention,stream}.metal ../../../attention-lab/b2.metal; do
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -I "$kernels" -c "$f" -o "$tmp/$(basename "$f" .metal).air"
done
taskpolicy -b nice -n 19 xcrun metallib "$tmp"/*.air -o "$tmp/matrix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" main.swift -o "$tmp/matrix"
mv "$tmp/matrix" "$tmp/matrix.metallib" build/
